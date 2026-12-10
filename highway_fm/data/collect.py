import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from typing import List

import gym
import highway_env  # noqa: F401
import numpy as np

from highway_fm.data.dataset import LMDBSampleWriter, Sample


def _collect_worker(
    worker_id: int,
    num_samples: int,
    n_actions: int,
    screen_height: int,
    screen_width: int,
    offscreen: bool,
    seed: int,
) -> List[Sample]:
    rng = np.random.default_rng(seed + worker_id)
    env = gym.make("highway-v0", disable_env_checker=True)
    env.configure({
        "policy_frequency": 10,
        "simulation_frequency": 10,
        "screen_height": screen_height,
        "screen_width": screen_width,
        "offscreen_rendering": offscreen,
        "manual_control": False,
        "offroad_terminal": True,
    })
    env.metadata["render_fps"] = 10

    collected: List[Sample] = []
    try:
        while len(collected) < num_samples:
            obs, info = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            reset = False
            step = 0
            post_done_steps = 0

            states, images, actions, speeds, dones, rewards = [], [], [], [], [], []
            action = 1  # IDLE
            hold_steps = int(rng.integers(3, 6))

            while not reset:
                if step == 0 or step % hold_steps == 0:
                    action = int(rng.integers(0, 5))
                    hold_steps = int(rng.integers(3, 6))

                obs, reward, done, truncated, info = env.step(action)
                img = env.render(mode="rgb_array")
                speed = info["speed"]
                executed_action = info.get("action", action)

                states.append(obs)
                images.append(img)
                actions.append(executed_action)
                speeds.append(speed)
                rewards.append(reward)
                dones.append(done)

                if done:
                    post_done_steps += 1
                    if post_done_steps >= 4:
                        reset = True
                elif truncated:
                    reset = True

                step += 1

            total_steps = len(states)
            for i in range(total_steps // n_actions):
                if len(collected) >= num_samples:
                    break
                n = (i * n_actions) + (total_steps % n_actions)
                collected.append(
                    Sample(
                        states=np.stack(states[n : n + n_actions]),
                        images=np.stack(images[n : n + n_actions]),
                        actions=np.stack(actions[n : n + n_actions]),
                        speeds=np.stack(speeds[n : n + n_actions]),
                        done=np.stack(dones[n : n + n_actions]),
                        reward=np.stack(rewards[n : n + n_actions]),
                    )
                )
    finally:
        env.close()

    return collected


def collect_samples(
    split: str = "train",
    num_samples: int = 10000,
    n_actions: int = 20,
    output_format: str = "lmdb",
    data_dir: str = "data",
    screen_height: int = 128,
    screen_width: int = 576,
    offscreen: bool = True,
    num_workers: int = 1,
    seed: int = 0,
) -> None:
    writer = None
    npz_dir = None
    if output_format == "lmdb":
        lmdb_path = os.path.join(data_dir, f"{split}.lmdb")
        writer = LMDBSampleWriter(lmdb_path)
    else:
        npz_dir = os.path.join(data_dir, split)
        os.makedirs(npz_dir, exist_ok=True)

    sample_index = 0
    try:
        if num_workers <= 1:
            samples = _collect_worker(
                worker_id=0,
                num_samples=num_samples,
                n_actions=n_actions,
                screen_height=screen_height,
                screen_width=screen_width,
                offscreen=offscreen,
                seed=seed,
            )
            batches = [samples]
        else:
            per_worker = [num_samples // num_workers] * num_workers
            for i in range(num_samples % num_workers):
                per_worker[i] += 1
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(
                        _collect_worker,
                        wid,
                        count,
                        n_actions,
                        screen_height,
                        screen_width,
                        offscreen,
                        seed,
                    )
                    for wid, count in enumerate(per_worker)
                    if count > 0
                ]
                batches = [f.result() for f in futures]

        for batch in batches:
            for sample in batch:
                if sample_index >= num_samples:
                    break
                if writer is not None:
                    writer.put(sample)
                else:
                    np.savez_compressed(
                        os.path.join(npz_dir, f"sample_{sample_index:04d}.npz"),
                        sample=sample,
                    )
                sample_index += 1
        print(f"Collected {sample_index} samples into {data_dir}/{split} ({output_format})")
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect highway_env trajectory samples.")
    parser.add_argument("--split", default="train", help="Dataset split name.")
    parser.add_argument("--num-samples", type=int, default=10000, help="Number of samples to collect.")
    parser.add_argument("--n-actions", type=int, default=20, help="Trajectory length per sample.")
    parser.add_argument("--format", choices=["lmdb", "npz"], default="lmdb", help="Output storage format.")
    parser.add_argument("--data-dir", default="data", help="Root data directory.")
    parser.add_argument("--screen-height", type=int, default=128, help="Rendered image height.")
    parser.add_argument("--screen-width", type=int, default=576, help="Rendered image width.")
    parser.add_argument("--no-offscreen", action="store_true", help="Disable offscreen rendering.")
    parser.add_argument("--num-workers", type=int, default=1, help="Number of parallel collection workers.")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed.")
    args = parser.parse_args()

    collect_samples(
        split=args.split,
        num_samples=args.num_samples,
        n_actions=args.n_actions,
        output_format=args.format,
        data_dir=args.data_dir,
        screen_height=args.screen_height,
        screen_width=args.screen_width,
        offscreen=not args.no_offscreen,
        num_workers=args.num_workers,
        seed=args.seed,
    )
