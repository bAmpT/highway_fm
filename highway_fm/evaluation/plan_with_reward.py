import argparse
import time
from typing import Dict, List, Optional, Tuple

import gym
import highway_env  # noqa: F401
import numpy as np
import pygame
import torch
import torchvision.transforms as T

from highway_fm.models.forward_model_latent_with_reward import (
    ForwardModel as BaseForwardModel,
)
from highway_fm.models.forward_model_latent_with_reward_unet import (
    ForwardModel as UNetForwardModel,
)

ACTIONS_ALL = {
    "LANE_LEFT": 0,
    "IDLE": 1,
    "LANE_RIGHT": 2,
    "FASTER": 3,
    "SLOWER": 4,
}
ACTIONS_ALL_INV = {v: k for k, v in ACTIONS_ALL.items()}


@torch.no_grad()
def predict_trajectory(
    states: torch.Tensor,
    images: torch.Tensor,
    actions: torch.Tensor,
    model: torch.nn.Module,
    action_repeat: int = 1,
    latent_std: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Roll out a batch of discrete action sequences `(horizon, population)` through `model`."""
    device = states.device
    population = states.shape[0]
    n_inputs = model.n_inputs
    predictions = []

    z = torch.empty(population, model.n_latent, dtype=torch.float32, device=device)
    z.normal_(0.0, latent_std)

    for i in range(actions.shape[0]):
        action_ = actions[i].long().to(device)
        for _ in range(action_repeat):
            pred_image, pred_state, pred_done, pred_reward = model.forward_step(
                states, images, action_, z=z
            )
            states = torch.cat([states[:, 1:n_inputs], pred_state.unsqueeze(1)], dim=1)
            images = torch.cat([images[:, 1:n_inputs], pred_image.unsqueeze(1)], dim=1)
            predictions.append((pred_image, pred_state, pred_done, pred_reward))

    return tuple(torch.stack(pred, dim=1) for pred in zip(*predictions))


@torch.no_grad()
def cem_planner(
    model: torch.nn.Module,
    states: torch.Tensor,
    images: torch.Tensor,
    action_size: int,
    action_repeat: int = 3,
    horizon: int = 5,
    population: int = 50,
    selection: int = 5,
    iterations: int = 6,
    crash_penalty: float = 1.0,
    latent_std: float = 0.1,
) -> int:
    """Cross-Entropy Method planner maximizing survival-weighted predicted return."""
    assert selection < population // 2, "Selection should be less than half of the population"

    device = states.device
    states_exp = states.expand(population, *states.shape[1:])
    images_exp = images.expand(population, *images.shape[1:])

    action_mean = torch.zeros(horizon, 1, action_size, device=device)
    action_std = torch.ones(horizon, 1, action_size, device=device)

    for _ in range(iterations):
        actions = action_mean + action_std * torch.randn(
            (horizon, population, action_size), device=device
        )
        actions_discrete = torch.argmax(actions, dim=-1)  # (horizon, population)

        _, _, pred_dones, pred_rewards = predict_trajectory(
            states_exp.clone(),
            images_exp.clone(),
            actions_discrete,
            model,
            action_repeat=action_repeat,
            latent_std=latent_std,
        )

        done_probs = torch.sigmoid(pred_dones).squeeze(-1)  # (population, T)
        rewards = pred_rewards.squeeze(-1)  # (population, T)
        survival = torch.cumprod(1.0 - done_probs, dim=1)
        returns = (rewards * survival - crash_penalty * done_probs).sum(dim=1)

        _, best = returns.topk(selection, dim=0, largest=True, sorted=False)
        best_actions = actions[:, best]

        action_mean = best_actions.mean(dim=1, keepdim=True)
        action_std = best_actions.std(dim=1, unbiased=False, keepdim=True).clamp(min=0.1)

    return int(torch.argmax(action_mean[0].squeeze(0), dim=-1).item())


def make_env(offscreen: bool = True) -> gym.Env:
    env = gym.make("highway-v0", disable_env_checker=True)
    env.configure({
        "policy_frequency": 10,
        "simulation_frequency": 10,
        "screen_height": 128,
        "screen_width": 576,
        "offscreen_rendering": offscreen,
        "offroad_terminal": True,
    })
    return env


def extract_state(obs: np.ndarray, all_vehicles: bool) -> np.ndarray:
    return obs.reshape(-1) if all_vehicles else obs[0]


def init_context(
    env: gym.Env,
    transform: T.Compose,
    n_inputs: int,
    device: torch.device,
    seed: Optional[int] = None,
    all_vehicles: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, float, int, bool]:
    obs, info = env.reset(seed=seed)
    states_list = []
    images_list = []
    ep_return = 0.0
    steps = 0
    done = False
    truncated = False

    for _ in range(n_inputs):
        obs, reward, done, truncated, info = env.step(ACTIONS_ALL["IDLE"])
        img = env.render(mode="rgb_array")
        states_list.append(extract_state(obs, all_vehicles))
        images_list.append(img)
        ep_return += float(reward)
        steps += 1
        if done or truncated:
            break

    while len(states_list) < n_inputs:
        states_list.append(states_list[-1])
        images_list.append(images_list[-1])

    states = torch.tensor(np.array(states_list), dtype=torch.float32, device=device).unsqueeze(0)
    images = torch.stack([transform(img) for img in images_list]).to(device).unsqueeze(0)
    return states, images, ep_return, steps, (done or truncated)


def run_policy_episode(
    env: gym.Env,
    policy_fn,
    transform: T.Compose,
    n_inputs: int,
    action_repeat: int,
    device: torch.device,
    seed: int,
    all_vehicles: bool = False,
    display=None,
    verbose: bool = False,
) -> Dict[str, float]:
    states, images, ep_return, steps, finished = init_context(
        env, transform, n_inputs, device, seed=seed, all_vehicles=all_vehicles
    )
    crashed = False
    speeds: List[float] = []

    while not finished:
        if display is not None:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return {
                        "return": ep_return,
                        "steps": steps,
                        "crashed": float(crashed),
                        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
                    }

        action = policy_fn(states, images)
        for _ in range(action_repeat):
            obs, reward, done, truncated, info = env.step(action)
            img = env.render(mode="rgb_array")
            ep_return += float(reward)
            steps += 1
            speeds.append(float(info.get("speed", 0.0)))

            state_t = torch.tensor(extract_state(obs, all_vehicles), dtype=torch.float32, device=device).unsqueeze(0)
            image_t = transform(img).to(device).unsqueeze(0)
            states = torch.cat([states[:, 1:n_inputs], state_t.unsqueeze(1)], dim=1)
            images = torch.cat([images[:, 1:n_inputs], image_t.unsqueeze(1)], dim=1)

            if display is not None:
                surf = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
                display.blit(surf, (0, 0))
                pygame.display.update()

            if done or truncated:
                crashed = bool(info.get("crashed", done))
                finished = True
                break

        if verbose:
            print(
                f"step={steps:03d} action={ACTIONS_ALL_INV[action]:10s} "
                f"reward={reward:.2f} speed={info.get('speed', 0.0):.1f} done={done}"
            )

    return {
        "return": ep_return,
        "steps": float(steps),
        "crashed": float(crashed),
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
    }


def summarize_results(name: str, results: List[Dict[str, float]]) -> None:
    rets = [r["return"] for r in results]
    steps = [r["steps"] for r in results]
    crashes = [r["crashed"] for r in results]
    speeds = [r["mean_speed"] for r in results]
    print(
        f"[{name:8s}] episodes={len(results)} | "
        f"return={np.mean(rets):.2f} +/- {np.std(rets):.2f} | "
        f"steps={np.mean(steps):.1f}/400 | "
        f"crash_rate={100.0 * np.mean(crashes):.1f}% | "
        f"mean_speed={np.mean(speeds):.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="CEM model-based planning on highway-v0.")
    parser.add_argument(
        "--checkpoint",
        default="data/models/forward_model_latent_with_reward_unet_best.pth",
        help="Path to trained forward model checkpoint.",
    )
    parser.add_argument("--model", choices=["unet", "base"], default="unet")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes.")
    parser.add_argument("--horizon", type=int, default=5, help="CEM planning horizon (in macro-steps).")
    parser.add_argument("--action-repeat", type=int, default=3, help="Steps per planned action.")
    parser.add_argument("--population", type=int, default=50, help="CEM candidate population size.")
    parser.add_argument("--selection", type=int, default=5, help="Top-k elites selected per CEM iteration.")
    parser.add_argument("--iterations", type=int, default=6, help="CEM optimization iterations.")
    parser.add_argument("--crash-penalty", type=float, default=1.0, help="Penalty weight for predicted done prob.")
    parser.add_argument("--latent-std", type=float, default=0.1, help="Prior std for latent z during rollouts.")
    parser.add_argument("--headless", action="store_true", help="Run without opening a pygame display window.")
    parser.add_argument("--compare-baselines", action="store_true", help="Also evaluate Random and Idle baselines.")
    parser.add_argument("--verbose", action="store_true", help="Print per-step planning logs.")
    parser.add_argument("--seed", type=int, default=100, help="Base episode seed.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)

    state_dict = torch.load(args.checkpoint, map_location=device, weights_only=True)
    inferred_state_dim = state_dict["state_encoder.layers.0.weight"].shape[1] // 3
    all_vehicles = inferred_state_dim > 5
    model = (
        UNetForwardModel(state_dim=inferred_state_dim).to(device)
        if args.model == "unet"
        else BaseForwardModel().to(device)
    )
    model.load_state_dict(state_dict)
    model.requires_grad_(False)
    model.eval()
    print(f"Loaded {args.checkpoint} (state_dim={inferred_state_dim}, all_vehicles={all_vehicles})")

    scale = 2
    transform = T.Compose([
        T.ToPILImage(),
        T.Resize((128 // scale, 576 // scale)),
        T.ToTensor(),
    ])

    display = None
    if not args.headless:
        pygame.init()
        display = pygame.display.set_mode((576, 128))

    env = make_env(offscreen=True)
    seeds = [args.seed + i for i in range(args.episodes)]

    try:
        cem_results = []
        t0 = time.time()
        for idx, ep_seed in enumerate(seeds):
            res = run_policy_episode(
                env,
                policy_fn=lambda st, im: cem_planner(
                    model,
                    st,
                    im,
                    env.action_space.n,
                    action_repeat=args.action_repeat,
                    horizon=args.horizon,
                    population=args.population,
                    selection=args.selection,
                    iterations=args.iterations,
                    crash_penalty=args.crash_penalty,
                    latent_std=args.latent_std,
                ),
                transform=transform,
                n_inputs=model.n_inputs,
                action_repeat=args.action_repeat,
                device=device,
                seed=ep_seed,
                all_vehicles=all_vehicles,
                display=display,
                verbose=args.verbose,
            )
            cem_results.append(res)
            print(
                f"CEM Episode {idx + 1}/{len(seeds)} (seed={ep_seed}): "
                f"return={res['return']:.2f}, steps={int(res['steps'])}, "
                f"crashed={bool(res['crashed'])}, speed={res['mean_speed']:.1f}",
                flush=True,
            )
        print(f"CEM evaluation finished in {time.time() - t0:.1f}s")
        summarize_results("CEM", cem_results)

        if args.compare_baselines:
            rng = np.random.default_rng(args.seed)
            rand_results = [
                run_policy_episode(
                    env,
                    policy_fn=lambda st, im: int(rng.integers(0, env.action_space.n)),
                    transform=transform,
                    n_inputs=model.n_inputs,
                    action_repeat=args.action_repeat,
                    device=device,
                    seed=ep_seed,
                )
                for ep_seed in seeds
            ]
            idle_results = [
                run_policy_episode(
                    env,
                    policy_fn=lambda st, im: ACTIONS_ALL["IDLE"],
                    transform=transform,
                    n_inputs=model.n_inputs,
                    action_repeat=args.action_repeat,
                    device=device,
                    seed=ep_seed,
                )
                for ep_seed in seeds
            ]
            summarize_results("Random", rand_results)
            summarize_results("Idle", idle_results)
    finally:
        if display is not None:
            pygame.quit()
        env.close()


if __name__ == "__main__":
    main()
