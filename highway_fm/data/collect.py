import argparse
import os
import numpy as np
import gym
import highway_env  # noqa: F401

from highway_fm.data.dataset import LMDBSampleWriter, Sample


def collect_samples(
    split: str = "train_vertical_3",
    num_samples: int = 10000,
    n_actions: int = 20,
    output_format: str = "lmdb",
    data_dir: str = "data",
) -> None:
    env = gym.make("highway-v0", render_mode="rgb_array")
    env.configure({
        "policy_frequency": 10,
        "simulation_frequency": 10,
        "screen_height": 192,
        "screen_width": 576,
        "offscreen_rendering": False,
        "manual_control": False,
        "offroad_terminal": True,
    })
    env.metadata["render_fps"] = 10

    obs, info = env.reset()
    print(obs.shape, info)

    sample_index = 0
    reset_steps = 0

    writer = None
    npz_dir = None
    if output_format == "lmdb":
        lmdb_path = os.path.join(data_dir, f"{split}.lmdb")
        writer = LMDBSampleWriter(lmdb_path)
    else:
        npz_dir = os.path.join(data_dir, split)
        os.makedirs(npz_dir, exist_ok=True)

    try:
        while sample_index < num_samples:
            reset = False
            step = 0

            states, images, actions, speeds, dones, rewards = [], [], [], [], [], []
            action = 1  # IDLE

            while not reset:
                action = np.random.randint(0, 5) if step % 5 == 4 or step == 0 else action
                obs, reward, done, truncated, info = env.step(action)

                img = env.render(mode="rgb_array")
                speed = info["speed"]
                action = info["action"]

                states.append(obs)
                images.append(img)
                actions.append(action)
                speeds.append(speed)
                rewards.append(reward)
                dones.append(done)

                if done:
                    reset_steps += 1
                    if reset_steps >= 4:
                        reset = True
                        obs, info = env.reset()
                        reset_steps = 0

                step += 1
                print(f"samples: {sample_index}, steps: {step}", end="\r")

            for i in range(len(states) // n_actions):
                n = (i * n_actions) + (len(states) % n_actions)
                sample = Sample(
                    states=np.stack(states)[n : n + n_actions],
                    images=np.stack(images)[n : n + n_actions],
                    actions=np.stack(actions)[n : n + n_actions],
                    speeds=np.stack(speeds)[n : n + n_actions],
                    done=np.stack(dones)[n : n + n_actions],
                    reward=np.stack(rewards)[n : n + n_actions],
                )
                if writer is not None:
                    writer.put(sample)
                else:
                    np.savez_compressed(
                        os.path.join(npz_dir, f"sample_{sample_index:04d}.npz"),
                        sample=sample,
                    )
                sample_index += 1
    finally:
        if writer is not None:
            writer.close()
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect highway_env trajectory samples.")
    parser.add_argument("--split", default="train_vertical_3", help="Dataset split name.")
    parser.add_argument("--num-samples", type=int, default=10000, help="Number of samples to collect.")
    parser.add_argument("--n-actions", type=int, default=20, help="Trajectory length per sample.")
    parser.add_argument("--format", choices=["lmdb", "npz"], default="lmdb", help="Output storage format.")
    parser.add_argument("--data-dir", default="data", help="Root data directory.")
    args = parser.parse_args()

    collect_samples(
        split=args.split,
        num_samples=args.num_samples,
        n_actions=args.n_actions,
        output_format=args.format,
        data_dir=args.data_dir,
    )
