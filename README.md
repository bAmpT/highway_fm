# highway_fm

Latent forward models and model-based planning experiments on `highway-v0` (`highway_env`).

The project trains action-conditioned world models in PyTorch from short trajectory snippets (`states`, downscaled RGB frames, `actions`, `done`, and `reward`), and uses them both for interactive imagination rollouts (`pygame`) and closed-loop Cross-Entropy Method (CEM) planning.

## Overview

Given a 3-step history (`n_inputs = 3`) of ego kinematic states (`5`-dim) and RGB observations (default `128×576` scaled by `2` to `64×288`), the forward models encode state, image, discrete action, and—in latent variants—a 64-dimensional stochastic latent vector `z`, then predict the next:

- RGB frame (`pred_image`) via a transposed-convolutional decoder with residual addition to the last frame
- Ego kinematic state (`pred_state`, clamped to `[-6, 6]`)
- Episode termination logits (`pred_done`)
- Step reward (`pred_reward`, `sigmoid`-activated)

During training of the latent models, `z` is inferred from the current context plus the encoded target frame (`target_img_encoder`) with KL regularization (`kld_loss`) and `latent_dropout` (sampling `z ~ N(0, I)`). At inference/planning time, `z` is sampled directly from a Gaussian prior.

### Discrete Action Space (`highway-v0`)

| ID | Action       |
| -- | ------------ |
| 0  | `LANE_LEFT`  |
| 1  | `IDLE`       |
| 2  | `LANE_RIGHT` |
| 3  | `FASTER`     |
| 4  | `SLOWER`     |

## Project Structure

```text
highway_fm/
├── highway_fm/
│   ├── data/
│   │   ├── collect.py          # Roll out highway-v0 and collect 20-step trajectories (LMDB or .npz)
│   │   ├── dataset.py          # Sample dataclass, LMDBSampleWriter, SampleDataset, convert_npz_to_lmdb
│   │   └── buffer.py           # Replay buffer skeleton
│   ├── models/
│   │   ├── forward_model.py                          # Deterministic image + state forward model
│   │   ├── forward_model_with_done.py                # Adds done prediction head
│   │   ├── forward_model_latent.py                   # Variational latent (64-dim) forward model
│   │   ├── forward_model_latent_with_reward.py       # Latent model + reward prediction head
│   │   ├── forward_model_latent_with_reward_unet.py  # Adds UNetwork bottleneck refinement block
│   │   ├── forward_model_latent_with_reward_vertical.py # Concatenated aggregation + GLU variant (576×192)
│   │   └── policy.py                                 # MLP policy head mapping hidden features to 5 actions
│   ├── training/
│   │   ├── train_fm.py
│   │   ├── train_fm_with_done.py
│   │   ├── train_fm_latent.py
│   │   ├── train_fm_latent_with_reward.py            # Multi-step training with W&B logging
│   │   ├── train_fm_latent_with_reward_vertical.py   # Multi-step training for vertical-frame variant
│   │   └── train_policy.py                           # Policy training prototype
│   ├── evaluation/
│   │   ├── plan_with_reward.py       # Closed-loop CEM planner on highway-v0
│   │   ├── eval_control_with_done.py # Interactive pygame rollout (with reward print)
│   │   ├── eval_control.py           # Interactive pygame rollout (without reward head)
│   │   └── test_fm_latent.py         # Multi-sample latent rollout image export
│   └── utils/
│       └── training.py         # MLP, cosine LR schedule with warmup, gradient norm logging
├── highway_env/                # Vendored highway_env package
├── scripts/
│   └── convert_to_lmdb.py      # CLI to convert legacy .npz directories to LMDB
├── tests/
│   └── test_dataset_lmdb.py    # Unit tests for LMDB dataset, DataLoader workers, and conversion
├── data/                       # Datasets (.npz / .lmdb) and saved checkpoints (data/models/)
├── pyproject.toml
└── setup.py
```

## Installation

Requires **Python >= 3.9** and a CUDA-capable GPU (training and evaluation scripts default to `torch.device("cuda")`).

```bash
pip install -e .
```

Core dependencies (declared in `pyproject.toml`): `torch`, `torchvision`, `numpy`, `lmdb`, `gym`, `matplotlib`, `pygame`, and `wandb`. The `highway_env` simulator is vendored in `./highway_env`.

## Data Collection & LMDB Dataset

`SampleDataset` (`highway_fm/data/dataset.py`) loads compressed trajectory samples from an LMDB database and lazily opens the LMDB handle per `DataLoader` worker for multiprocessing safety.

### Collect new samples

Run from the repository root to collect `20`-step trajectory samples in `highway-v0` at `10 Hz`:

```bash
python -m highway_fm.data.collect --split train --num-samples 10000 --n-actions 20 --format lmdb
```

Options:
- `--split`: Dataset split name (default: `train_vertical_3`)
- `--num-samples`: Total samples to record (default: `10000`)
- `--n-actions`: Trajectory length per sample (default: `20`)
- `--format`: `lmdb` or `npz` (default: `lmdb`)
- `--data-dir`: Root output directory (default: `data`)

### Convert legacy `.npz` datasets to LMDB

```bash
python scripts/convert_to_lmdb.py data/train data/train.lmdb
```

Optional flags: `--map-size-gb` (default `10.0`), `--commit-interval` (default `500`), and `--compress-level` (`0–9`, default `6`, `0` disables zlib compression).

## Training

Run training scripts as modules from the repository root (note that scripts expect the configured `data_path`—e.g. `data/train.lmdb` or `data/train_with_done.lmdb`—and output directories like `models/` to exist or be adjusted in the script):

```bash
# Train the variational latent forward model with reward prediction (logs to Weights & Biases)
python -m highway_fm.training.train_fm_latent_with_reward

# Other model variants
python -m highway_fm.training.train_fm
python -m highway_fm.training.train_fm_with_done
python -m highway_fm.training.train_fm_latent
python -m highway_fm.training.train_fm_latent_with_reward_vertical
```

Periodically during training, scripts save open-loop rollout frames to `images/` and model weights (`state_dict`) to `.pth` files.

## Evaluation & Planning

### Model-Based Planning (CEM)

`highway_fm/evaluation/plan_with_reward.py` runs closed-loop Cross-Entropy Method planning (`cem_planner`) on `highway-v0` using the `UNetwork` latent forward model (`highway_fm/models/forward_model_latent_with_reward_unet.py`). It auto-detects `state_dim` (`5` ego-only or `25` all-5-vehicles) from the checkpoint:

```bash
python -m highway_fm.evaluation.plan_with_reward \
  --checkpoint data/models/forward_model_latent_with_reward_unet_best.pth \
  --episodes 10 --headless --compare-baselines
```

At each planning step (`action_repeat = 3`), the planner rolls out `population = 50` (configurable) candidate action sequences of length `horizon = 5`, scores trajectories by survival-weighted predicted cumulative reward minus a crash penalty (`done` probability), and executes the best first action in `highway-v0`.

### Training the Forward Model for CEM

Collect a matching LMDB dataset and train `UNetForwardModel` with all-vehicle kinematics (`--all-vehicles`), foreground-weighted image loss (`--fg-weight 25.0`), and autoregressive rollout curriculum (`--ar-prob 0.6`):

```bash
python -m highway_fm.data.collect --split train_clean --num-samples 2500 --format lmdb --num-workers 4
python -m highway_fm.training.train_fm_latent_with_reward \
  --data-path data/train_clean.lmdb --model unet --all-vehicles \
  --epochs 40 --n-steps 15 --ar-prob 0.6 --fg-weight 25.0 --no-wandb
```

### Interactive World-Model Control (`pygame`)

Step through the learned forward model interactively in a `pygame` window (`data/models/forward_model_with_done.pth`):

```bash
python -m highway_fm.evaluation.eval_control
```

Controls:
- `↑` / `↓`: `LANE_LEFT` / `LANE_RIGHT`
- `→` / `←`: `FASTER` / `SLOWER`
- `R`: Reset environment context
- `Esc`: Quit

## Pretrained Checkpoints (`data/models/`)

- `data/models/forward_model_with_done.pth`
- `data/models/forward_model_latent.pth`
- `data/models/forward_model_latent_with_reward_unet_sigmoid_n_steps=10-epochs=100.pth`

## Tests

Run the LMDB dataset unit tests with:

```bash
python -m unittest discover -s tests
```

## Credits

This project builds on [PPUU](https://github.com/Atcold/pytorch-PPUU) (*Model-Predictive Policy Learning with Uncertainty Regularization for Driving in Dense Traffic*, Henaff, Canziani & LeCun, ICLR 2019). The latent-variable forward model design and the model-based planning approach are based on that work. Thanks to the authors for releasing their code.

The driving simulator is [highway-env](https://github.com/Farama-Foundation/HighwayEnv) by Edouard Leurent.
