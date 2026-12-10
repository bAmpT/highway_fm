# FIXME — Codebase Bug Review

> **Status:** All 26 issues below have been fixed and verified with unit tests (`tests/test_dataset_lmdb.py`, `tests/test_models_and_planner.py`) and end-to-end training + CEM planning evaluation on `highway-v0`.

This document lists bugs, crashes, and silent training/planning defects found during a review of `highway_fm`.

---

## Critical (Runtime Crashes)

### 1. `eval_control.py` calls `forward_model_with_done.ForwardModel.forward_step` with wrong arity and return unpacking
- **File:** `highway_fm/evaluation/eval_control.py` (lines 58–60, 120–127)
- **Cause:** `eval_control.py` imports `ForwardModel` from `highway_fm.models.forward_model_with_done`, whose `forward_step(self, states, images, action)` takes 3 arguments and returns 3 values `(pred_image, pred_state, pred_done)`. Line 121 passes a 4th argument `z` and unpacks 4 return values (`pred_image, pred_state, pred_done, pred_reward`), raising `TypeError` (and `ValueError` on unpack).
- **Fix:** Either remove `z` and `pred_reward` (matching `eval_control_with_done.py`), or switch the import/checkpoint to a latent-with-reward model (`forward_model_latent_with_reward` / `forward_model_latent_with_reward_unet`).

### 2. `train_fm_latent.py` calls `get_latent`, `forward_step`, and `inference` with mismatched signatures
- **File:** `highway_fm/training/train_fm_latent.py` (lines 44–54, 75)
- **Cause:**
  - Lines 44–48 call `model.get_latent(raw_images_context, raw_target_image, latent_dropout=0.5)`, but `forward_model_latent.ForwardModel.get_latent(self, state, image, target_image, latent_dropout=0.0)` expects **3 encoded feature tensors** (`state`, `image`, `target_image`), raising `TypeError`.
  - Lines 49–54 and line 75 unpack 3 values (`pred_images, pred_states, pred_dones`), but `forward_model_latent.ForwardModel.forward_step` and `inference` both return **4 values** `(..., pred_reward)`, raising `ValueError`.
- **Fix:** Use `model.forward(...)` (or call `forward_step(..., target_image=...)` with `z=None`) and unpack all 4 outputs.

### 3. `test_fm_latent.py` unpacks 3 values from a 4-tuple and loads a nonexistent checkpoint
- **File:** `highway_fm/evaluation/test_fm_latent.py` (lines 29, 45, 53)
- **Cause:**
  - Line 29 loads `data/models/forward_model_latent_tmp.pth` (only `data/models/forward_model_latent.pth` exists).
  - Line 45 unpacks `model.inference(...)` into 3 variables, while `forward_model_latent.ForwardModel.inference` returns 4 (`pred_images, pred_states, pred_dones, pred_rewards`), raising `ValueError`.
  - Line 53 attempts to save weights to `models/forward_model_latent_tmp.pth` inside an evaluation script.
- **Fix:** Load `data/models/forward_model_latent.pth`, unpack all 4 return values, and remove the `torch.save` call.

### 4. `grad_norm()` crashes with `AttributeError` when any parameter has `p.grad is None`
- **File:** `highway_fm/utils/training.py` (lines 41–49)
- **Cause:**
  ```python
  if p.grad is None:
      pass #pdb.set_trace()
  param_norm = p.grad.data.norm(2)
  ```
  `pass` falls through to `p.grad.data.norm(2)`, raising `AttributeError: 'NoneType' object has no attribute 'data'`. In `train_fm_latent_with_reward.py` (`latent_dropout = 0.5`, `n_steps = 10`), whenever dropout triggers on all 10 steps of a batch ($p = 0.5^{10}$), `target_img_encoder` and `latent_decoder` have `p.grad is None` and crash training mid-run. Additionally, if all grads are `None`, `total_norm` remains a Python `float`, causing `.item()` in the caller to fail.
- **Fix:** Replace `pass` with `continue` and return a `torch.Tensor` (or handle float in callers).

### 5. `forward_model_with_done.ForwardModel.forward()` uses wrong dictionary key `"dones"`
- **File:** `highway_fm/models/forward_model_with_done.py` (line 183)
- **Cause:** Accesses `sample["dones"]`, whereas `SampleDataset.__getitem__` returns `"done"` (singular), raising `KeyError: 'dones'`.
- **Fix:** Change `sample["dones"]` to `sample["done"]`.

### 6. Checkpoint saving fails because `models/` directory is never created
- **Files:**
  - `highway_fm/training/train_fm.py` (line 80)
  - `highway_fm/training/train_fm_with_done.py` (line 76)
  - `highway_fm/training/train_fm_latent.py` (line 84)
  - `highway_fm/training/train_fm_latent_with_reward.py` (line 128)
  - `highway_fm/training/train_fm_latent_with_reward_vertical.py` (lines 133, 135)
- **Cause:** All training scripts call `torch.save(model.state_dict(), "models/...")` without `os.makedirs("models", exist_ok=True)` (and the repo stores checkpoints under `data/models/`). Training completes all epochs and then crashes on save.
- **Fix:** Save to `data/models/...` and call `os.makedirs("data/models", exist_ok=True)` before saving.

### 7. `train_policy.py` has an infinite loop and loads a nonexistent path
- **File:** `highway_fm/training/train_policy.py` (lines 33, 47–66)
- **Cause:**
  - Line 33 loads `"models/forward_model_with_done.pth"` instead of `"data/models/forward_model_with_done.pth"`.
  - Line 47 loops `while sample_index < 10000:` without ever incrementing `sample_index`, never trains `model`, and ignores `truncated` in `while not done:`.
- **Fix:** Fix checkpoint path, handle `done or truncated`, implement replay buffer / policy update, and increment `sample_index`.

---

## High (Silent Math, Training & Planning Bugs)

### 8. `plan_with_reward.py` slices the wrong axis of `obs`, corrupting ego state during closed-loop planning
- **File:** `highway_fm/evaluation/plan_with_reward.py` (line 163)
- **Cause:** `obs` from `highway-v0` has shape `(5, 5)` (5 vehicles × 5 features: `[presence, x, y, vx, vy]`).
  - Line 117 correctly takes `torch.tensor(states)[:, 0]` on a `(3, 5, 5)` list of observations to extract ego vehicle (row 0) across 3 timesteps.
  - Line 163 takes `torch.tensor(obs, dtype=torch.float32)[:, 0]` on a single `(5, 5)` observation, which extracts **column 0 (`presence` of all 5 vehicles)** instead of **row 0 (ego vehicle's 5 features)**.
- **Fix:** Change line 163 to `states_ = torch.tensor(obs[0], dtype=torch.float32).to(DEVICE).unsqueeze(0)`.

### 9. Off-by-one target alignment in `train_fm_latent_with_reward.py` and `train_fm_latent_with_reward_vertical.py`
- **Files:**
  - `highway_fm/training/train_fm_latent_with_reward.py` (lines 71–80)
  - `highway_fm/training/train_fm_latent_with_reward_vertical.py` (lines 72–80)
- **Cause:** `ForwardModel.forward()` uses context `[index : index+3]`, encodes `target_image` at `index+3`, and conditions on `actions` at `index+3`—predicting timestep `start_idx + n_inputs` (`start_idx + 3`). However, both training scripts slice ground truth starting at `index = start_idx + n_inputs + 1` (`start_idx + 4`), training the model to predict `t+4` while conditioning the VAE posterior on `t+3`.
- **Fix:** Set `index = start_idx + n_inputs` (or align `target_image` and `actions` with the intended target timestep).

### 10. `kld_loss` is overwritten every step in `ForwardModel.forward()` instead of accumulated
- **Files:**
  - `highway_fm/models/forward_model_latent.py` (lines 216–242)
  - `highway_fm/models/forward_model_latent_with_reward.py` (lines 204–230)
  - `highway_fm/models/forward_model_latent_with_reward_unet.py` (lines 216–242)
  - `highway_fm/models/forward_model_latent_with_reward_vertical.py` (lines 229–255)
- **Cause:** Inside `for i in range(0, n_steps):`, `kld_loss` is reassigned on every iteration (`(...), kld_loss = self.forward_step(...)`). Only the KL divergence of the last step (`i = n_steps - 1`) is returned; earlier steps receive no KL regularization, and if `latent_dropout` triggers on the last step, `kld_loss` is `0`.
- **Fix:** Accumulate `total_kld_loss += kld_loss` across all `n_steps` and return `total_kld_loss / n_steps`.

### 11. In-place mutation of `lr` breaks the cosine learning-rate schedule
- **File:** `highway_fm/training/train_fm_latent_with_reward.py` (lines 35–36, 63)
- **Cause:** Line 63 executes:
  ```python
  lr = get_lr(iter_num, warmup_iters, lr_decay_iters, lr, min_lr=1e-6)
  ```
  Passing `lr` as the base `learning_rate` and overwriting `lr` with the decayed result causes decay to compound every iteration (and would permanently zero out `lr` on `iter_num = 0` if `warmup_iters > 0`). It also hardcodes `min_lr=1e-6`, ignoring the `min_lr = 6e-5` variable on line 36.
- **Fix:** Keep `base_lr = 7e-4` immutable and write `current_lr = get_lr(iter_num, warmup_iters, lr_decay_iters, base_lr, min_lr=min_lr)`.

### 12. `logvar` is clamped *after* `reparameterize()` in `get_latent()`
- **Files:**
  - `highway_fm/models/forward_model_latent.py` (lines 258–259)
  - `highway_fm/models/forward_model_latent_with_reward.py` (lines 246–247)
  - `highway_fm/models/forward_model_latent_with_reward_unet.py` (lines 258–259)
  - `highway_fm/models/forward_model_latent_with_reward_vertical.py` (lines 271–272)
- **Cause:** `z = self.reparameterize(mu, logvar, True)` computes `logvar.mul(0.5).exp_()` *before* `logvar = torch.clamp(logvar, max=4)`, so large `logvar` values can still overflow to `inf`/`NaN` during sampling.
- **Fix:** Clamp `logvar` *before* calling `self.reparameterize(mu, logvar, True)`.

### 13. `fm.requires_grad_ = False` shadows the `nn.Module.requires_grad_` method instead of freezing parameters
- **Files:**
  - `highway_fm/evaluation/plan_with_reward.py` (line 125)
  - `highway_fm/evaluation/eval_control.py` (line 61)
  - `highway_fm/evaluation/eval_control_with_done.py` (line 61)
  - `highway_fm/training/train_policy.py` (line 34)
- **Cause:** `requires_grad_` is a method on `nn.Module`, not a boolean attribute. Assigning `False` overwrites the method and leaves all parameter `requires_grad` flags set to `True`.
- **Fix:** Call `fm.requires_grad_(False)`.

### 14. `predict_trajectory()` ignores its `model` parameter and uses global `fm`
- **File:** `highway_fm/evaluation/plan_with_reward.py` (lines 42, 48–49)
- **Cause:** Line 49 calls `fm.forward_step(...)` instead of `model.forward_step(...)`. Additionally, line 48 reshapes `actions[i]` (shape `(population,)`) to `(1, population)` via `.unsqueeze(0)`, relying on `.view(image.size())` inside `forward_step` to accidentally realign the batch dimension.
- **Fix:** Call `model.forward_step(...)` and pass `actions[i].long().to(DEVICE)` (shape `(population,)`).

### 15. `train_fm_latent_with_reward_vertical.py` zeros out step-0 image loss and saves a checkpoint on every batch
- **File:** `highway_fm/training/train_fm_latent_with_reward_vertical.py` (lines 49, 82–84, 132–133)
- **Cause:**
  - Line 49 unconditionally loads `data/models/forward_model_latent_with_reward_vertical_tmp.pth` (not present in `data/models/`).
  - Line 82 uses `torch.arange(pred_images.shape[1])`, which starts at `0`, zeroing out the image reconstruction loss for the first predicted step (`i = 0`).
  - Lines 132–133 (`if epoch_ndx % 10 == 0: torch.save(...)`) are indented inside `for batch_ndx, sample in enumerate(loader):`, overwriting the checkpoint on every batch of epochs 0, 10, 20, etc.
- **Fix:** Guard checkpoint loading behind an existence check/flag, use `torch.arange(1, pred_images.shape[1] + 1)`, and dedent checkpoint saving to the epoch loop.

---

## Medium (Edge Cases, Misaligned Indices & Incomplete Code)

### 16. `collect.py` ignores `truncated`, can overshoot `num_samples`, and uses `192×576` instead of `128×576`
- **File:** `highway_fm/data/collect.py` (lines 21–22, 45, 67–72, 77–94)
- **Cause:**
  - Line 67 only checks `if done:`, ignoring `truncated` (which triggers in `highway-v0` when episode `duration` expires without a crash).
  - The inner `for i in range(len(states) // n_actions):` loop does not stop when `sample_index >= num_samples`.
  - Hardcodes `screen_height: 192, screen_width: 576`, whereas `SampleDataset` defaults to `(128, 576)` and horizontal eval/planning scripts configure `screen_height: 128`.
- **Fix:** Check `if done or truncated:`, break the inner loop once `sample_index >= num_samples`, and expose `--screen-height` / `--screen-width` CLI arguments.

### 17. `plan_with_reward.py` never handles `pygame` events, never renders to its window, and never resets on `done`/`truncated`
- **File:** `highway_fm/evaluation/plan_with_reward.py` (lines 131, 145–186)
- **Cause:** Creates a `pygame` display on line 131 but never calls `pygame.event.get()` or draws to `display`, causing the window to hang. Also never resets `env` or re-initializes the 3-frame context when `done` or `truncated` is `True` (and lines 186–187 are unreachable).
- **Fix:** Handle `pygame.QUIT` / `ESC` to break out of the loop, render frames (or remove unused `pygame` setup), and reset `env` + context buffer on `done or truncated`.

### 18. `start_idx` in `train_fm_latent_with_reward.py` is always `0` and crashes if `n_steps > 10`
- **Files:**
  - `highway_fm/training/train_fm_latent_with_reward.py` (line 69)
  - `highway_fm/training/train_fm_latent_with_reward_vertical.py` (line 70)
- **Cause:** `torch.randint(0, 20 - n_inputs - n_steps - 1 - 5, (1,))` evaluates to `torch.randint(0, 1, (1,))` when `n_inputs=3, n_steps=10`, so `start_idx` is always `0` (and raising `n_steps` to `11` crashes with `RuntimeError`).
- **Fix:** Compute the exact valid upper bound `max_start = seq_len - n_inputs - n_steps + 1` (after fixing bug #9) and use `int(torch.randint(0, max_start, (1,)).item())`.

### 19. `inference()` has an `UnboundLocalError` for non-`int` / non-`None` actions and action index misalignment
- **Files:** All `highway_fm/models/forward_model*.py` (`inference` method)
- **Cause:**
  - Only handles `type(action) == int` and `action is None`; passing a `torch.Tensor` or `np.integer` leaves `actions_` undefined (`UnboundLocalError`).
  - When `action is None`, indexing `actions[:, [i]]` starts at timestep `0` instead of `self.n_inputs` and raises `IndexError` if `n_steps > actions.shape[1]`.
- **Fix:** Support `isinstance(action, (int, np.integer))`, `torch.Tensor`, and `None` explicitly, and align `actions` indexing with the predicted step.

### 20. `forward_step()` raises `UnboundLocalError` if both `z` and `target_image` are passed
- **Files:** All 4 `highway_fm/models/forward_model_latent*.py` (`forward_step` method)
- **Cause:** `kld_loss` is only assigned inside `if z is None:`, but the return check is `if target_image is not None: return (...), kld_loss`.
- **Fix:** Initialize `kld_loss = None` or guard the return on `if z is None:`.

### 21. `forward_model_latent_with_reward_vertical.py` leaves `pred_image` unbounded
- **File:** `highway_fm/models/forward_model_latent_with_reward_vertical.py` (line 198)
- **Cause:** `pred_image = self.glu(pred_image + images[:, -1])` uses `ReLU` gating without `sigmoid` or clamping, allowing pixel values outside `[0, 1]` to accumulate during autoregressive rollouts in `inference()`.
- **Fix:** Clamp or apply `torch.sigmoid` to `pred_image` consistently with the other forward models.

### 22. `ResidualUpsampling.__init__` crashes if `size` is a tuple
- **Files:**
  - `highway_fm/models/forward_model.py` (line 32)
  - `highway_fm/models/forward_model_with_done.py` (line 32)
- **Cause:** `self.up_sampling = nn.Upsample(size=float(size))` raises `TypeError` when `size` is a `(H, W)` tuple.
- **Fix:** Pass `size=size` directly without casting to `float`.

### 23. `Buffer` class is unimplemented
- **File:** `highway_fm/data/buffer.py` (lines 5–17)
- **Cause:** `add`, `sample`, and `count` are empty `pass` stubs.
- **Fix:** Implement the replay buffer or remove if unused.

---

## Low (Code Hygiene & Minor Issues)

### 24. Inconsistent action indexing in `forward_model.py` and `forward_model_with_done.py`
- **Files:** `highway_fm/models/forward_model.py` (line 191), `highway_fm/models/forward_model_with_done.py` (line 192)
- **Cause:** `forward()` passes `actions[:, [i]]` (oldest context frame) when predicting frame `i + self.n_inputs`, whereas the training loops (`train_fm.py`, `train_fm_with_done.py`) pass `actions[:, [start_idx + 3]]`.

### 25. Visualization saves only the blue channel instead of RGB
- **Files:** `highway_fm/training/train_fm.py` (line 77), `train_fm_with_done.py` (line 73), `train_fm_latent.py` (line 81), `evaluation/test_fm_latent.py` (line 51)
- **Cause:** Slices `[:, :, 2]` before `plt.imsave(...)`, saving a single channel with Matplotlib's default colormap instead of the 3-channel RGB image.

### 26. Redundant local `to_device` definitions and inaccurate return type annotation in `SampleDataset`
- **Files:** `highway_fm/training/train_fm*.py`, `highway_fm/evaluation/test_fm_latent.py`, `highway_fm/data/dataset.py` (line 163)
- **Cause:** Training/eval scripts import `to_device` from `highway_fm.utils.training` and then immediately redefine it locally. In `dataset.py`, `SampleDataset.__getitem__` is annotated as returning `Dict[str, torch.Tensor]` even though `states`, `actions`, `speeds`, `done`, and `reward` are returned as `np.ndarray`.
