import csv
from datetime import datetime, timezone
import json
import math
import os
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    import wandb
except ImportError:
    wandb = None


ACTION_NAMES = {
    0: "LANE_LEFT",
    1: "IDLE",
    2: "LANE_RIGHT",
    3: "FASTER",
    4: "SLOWER",
}


def _to_device_batch(sample: dict, device: torch.device) -> dict:
    out = {}
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = torch.as_tensor(v, device=device)
    return out


def _ensure_batched_sample(sample: dict, device: torch.device, max_batch: Optional[int] = None) -> dict:
    batch = _to_device_batch(sample, device)
    if batch["images"].ndim == 4:
        batch = {k: v.unsqueeze(0) for k, v in batch.items()}
    if max_batch is not None and batch["images"].shape[0] > max_batch:
        batch = {k: v[:max_batch] for k, v in batch.items()}
    return batch


def _laplacian_var(gray: torch.Tensor) -> torch.Tensor:
    # gray: (..., H, W)
    lap = (
        -4.0 * gray[..., 1:-1, 1:-1]
        + gray[..., :-2, 1:-1]
        + gray[..., 2:, 1:-1]
        + gray[..., 1:-1, :-2]
        + gray[..., 1:-1, 2:]
    )
    return lap.var(dim=(-2, -1), unbiased=False)


def compute_sharpness_metrics(
    gt_imgs: torch.Tensor,
    pred_imgs: torch.Tensor,
    steps: Sequence[int] = (0, 4, 9, 14),
) -> Dict[str, float]:
    """Compute per-horizon sharpness, PSNR, foreground area, and foreground IoU on `(B, T, 3, H, W)` tensors."""
    T_len = min(gt_imgs.shape[1], pred_imgs.shape[1])
    metrics: Dict[str, float] = {}

    for t in steps:
        if t >= T_len:
            continue
        gt_t = gt_imgs[:, t].detach().float().clamp(0.0, 1.0)
        pr_t = pred_imgs[:, t].detach().float().clamp(0.0, 1.0)

        gt_gray = gt_t.mean(dim=1)
        pr_gray = pr_t.mean(dim=1)
        gt_lap = float(_laplacian_var(gt_gray).mean().item())
        pr_lap = float(_laplacian_var(pr_gray).mean().item())

        mse = float((gt_t - pr_t).pow(2).mean().item())
        psnr = -10.0 * math.log10(max(mse, 1e-10))

        gt_fg = float((gt_t > 0.1).float().mean().item())
        pr_fg = float((pr_t > 0.1).float().mean().item())

        gt_mask = gt_t > 0.15
        pr_mask = pr_t > 0.15
        inter = float((gt_mask & pr_mask).sum().item())
        union = float((gt_mask | pr_mask).sum().item())
        fg_iou = inter / max(union, 1.0)

        gt_car_mask = (gt_t.max(dim=1).values - gt_t.min(dim=1).values) > 0.15
        pr_car_mask = (pr_t.max(dim=1).values - pr_t.min(dim=1).values) > 0.15
        gt_car = float(gt_car_mask.float().mean().item())
        pr_car = float(pr_car_mask.float().mean().item())
        car_inter = float((gt_car_mask & pr_car_mask).sum().item())
        car_union = float((gt_car_mask | pr_car_mask).sum().item())
        car_iou = car_inter / max(car_union, 1.0)

        step_label = t + 1
        metrics[f"sharpness/lap_ratio_t{step_label}"] = pr_lap / max(gt_lap, 1e-9)
        metrics[f"sharpness/mse_t{step_label}"] = mse
        metrics[f"sharpness/psnr_t{step_label}"] = psnr
        metrics[f"sharpness/gt_fg_t{step_label}"] = gt_fg
        metrics[f"sharpness/pred_fg_t{step_label}"] = pr_fg
        metrics[f"sharpness/fg_iou_t{step_label}"] = fg_iou
        metrics[f"sharpness/gt_car_t{step_label}"] = gt_car
        metrics[f"sharpness/pred_car_t{step_label}"] = pr_car
        metrics[f"sharpness/car_iou_t{step_label}"] = car_iou

    return metrics


@torch.no_grad()
def compute_latent_and_action_metrics(
    model: torch.nn.Module,
    sample: dict,
    device: torch.device,
    n_z_samples: int = 8,
    action_horizon: int = 5,
) -> Dict[str, float]:
    """Measure posterior health, z-sensitivity, feature norms in hx, and action sensitivity."""
    was_training = model.training
    model.eval()
    try:
        batch = _ensure_batched_sample(sample, device, max_batch=4)
        n_inputs = model.n_inputs
        B = batch["states"].shape[0]
        states = batch["states"][:, :n_inputs]
        images = batch["images"][:, :n_inputs]
        action = batch["actions"][:, [n_inputs]]
        target_image = batch["images"][:, [n_inputs]]

        state_enc = model.state_encoder(states.contiguous().view(B, -1))
        act_enc = model.action_encoder(model.one_hot(action))
        img_enc = model.img_encoder(images)
        tgt_enc = model.target_img_encoder(target_image)

        hz = img_enc + state_enc.view(img_enc.size()) + tgt_enc
        mu_logvar = model.latent_decoder(hz.view(B, -1)).view(B, 2, -1)
        mu = mu_logvar[:, 0]
        logvar = torch.clamp(mu_logvar[:, 1], min=-10.0, max=4.0)
        std = (0.5 * logvar).exp()

        kld = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()

        lat_mu = model.latent_encoder(mu)
        z_prior = torch.randn(B, model.n_latent, device=device)
        lat_prior = model.latent_encoder(z_prior)

        # 1-step posterior (mu) vs z=0
        p_post_img, _, _, _ = model.forward_step(states, images, action, z=mu)
        z_zero = torch.zeros(B, model.n_latent, device=device)
        p_zero_img, _, _, _ = model.forward_step(states, images, action, z=z_zero)
        post_diff = (p_post_img - p_zero_img).abs()

        # Multiple draws of z ~ N(0, 1.0) and z ~ N(0, 0.1)
        z1_imgs = torch.stack(
            [
                model.forward_step(
                    states, images, action, z=torch.randn(B, model.n_latent, device=device)
                )[0]
                for _ in range(n_z_samples)
            ],
            dim=0,
        )
        z1_std = z1_imgs.std(dim=0, unbiased=False)

        z01_imgs = torch.stack(
            [
                model.forward_step(
                    states, images, action, z=torch.randn(B, model.n_latent, device=device) * 0.1
                )[0]
                for _ in range(n_z_samples)
            ],
            dim=0,
        )
        z01_std = z01_imgs.std(dim=0, unbiased=False)

        # Action sensitivity over action_horizon steps holding a single fixed z ~ N(0, 1.0)
        act_imgs, act_states, act_rews = [], [], []
        fixed_z = torch.randn(B, model.n_latent, device=device)
        for act_id in range(5):
            st_cur = states.clone()
            im_cur = images.clone()
            act_tensor = torch.full((B, 1), act_id, dtype=torch.long, device=device)
            p_im, p_st, _, p_rw = None, None, None, None
            for _ in range(action_horizon):
                p_im, p_st, _, p_rw = model.forward_step(st_cur, im_cur, act_tensor, z=fixed_z)
                st_cur = torch.cat([st_cur[:, 1:n_inputs], p_st.unsqueeze(1)], dim=1)
                im_cur = torch.cat([im_cur[:, 1:n_inputs], p_im.unsqueeze(1)], dim=1)
            act_imgs.append(p_im)
            act_states.append(p_st)
            act_rews.append(p_rw)

        act_img_std = torch.stack(act_imgs, dim=0).std(dim=0, unbiased=False).mean()
        act_state_std = torch.stack(act_states, dim=0).std(dim=0, unbiased=False).mean()
        act_rew_std = torch.stack(act_rews, dim=0).std(dim=0, unbiased=False).mean()

        return {
            "latent/mu_mean": float(mu.mean().item()),
            "latent/mu_std": float(mu.std(unbiased=False).item()),
            "latent/mu_abs_max": float(mu.abs().max().item()),
            "latent/post_std_mean": float(std.mean().item()),
            "latent/kld_val": float(kld.item()),
            "latent/norm_img": float(img_enc.flatten(1).norm(dim=1).mean().item()),
            "latent/norm_state": float(state_enc.flatten(1).norm(dim=1).mean().item()),
            "latent/norm_action": float(act_enc.flatten(1).norm(dim=1).mean().item()),
            "latent/norm_latent_mu": float(lat_mu.flatten(1).norm(dim=1).mean().item()),
            "latent/norm_latent_prior": float(lat_prior.flatten(1).norm(dim=1).mean().item()),
            "latent/post_vs_zero_mae": float(post_diff.mean().item()),
            "latent/post_vs_zero_max": float(post_diff.max().item()),
            "latent/across_z1_pixel_std": float(z1_std.mean().item()),
            "latent/across_z1_pixel_std_max": float(z1_std.max().item()),
            "latent/across_z01_pixel_std": float(z01_std.mean().item()),
            "action/across_action_img_std": float(act_img_std.item()),
            "action/across_action_state_std": float(act_state_std.item()),
            "action/across_action_rew_std": float(act_rew_std.item()),
        }
    finally:
        model.train(was_training)


def _to_hwc(img_chw: torch.Tensor) -> np.ndarray:
    return np.clip(img_chw.detach().cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)


@torch.no_grad()
def save_rollout_visuals(
    model: torch.nn.Module,
    sample_1: dict,
    device: torch.device,
    out_dir: str,
    tag: str,
    steps: Sequence[int] = (0, 2, 4, 9, 14),
    latent_std: float = 1.0,
) -> Dict[str, str]:
    """Save gt_vs_pred, multimodal_z, and action-conditioned rollout grids for a single sample."""
    os.makedirs(out_dir, exist_ok=True)
    was_training = model.training
    model.eval()
    try:
        batch = _ensure_batched_sample(sample_1, device, max_batch=1)
        n_inputs = model.n_inputs
        avail_steps = batch["images"].shape[1] - n_inputs
        valid_steps = [t for t in steps if 0 <= t < avail_steps]
        if not valid_steps:
            valid_steps = [0]
        max_step = max(valid_steps)

        p_imgs, _, p_dones, p_rews = model.inference(
            batch, action=None, n_steps=max_step + 1, latent_std=latent_std
        )

        # 1. GT vs Open-Loop Predicted
        n_rows = 1 + len(valid_steps)
        fig, axes = plt.subplots(n_rows, 2, figsize=(14, 2.2 * n_rows))
        fig.suptitle(f"{tag} — Ground Truth (Left) vs Open-Loop Predicted (Right)", fontsize=13)
        ctx_img = _to_hwc(batch["images"][0, n_inputs - 1])
        axes[0, 0].imshow(ctx_img)
        axes[0, 0].set_title("Context t=0 (last input)")
        axes[0, 0].axis("off")
        axes[0, 1].imshow(ctx_img)
        axes[0, 1].set_title("Context t=0 (same input)")
        axes[0, 1].axis("off")

        for row, t in enumerate(valid_steps, start=1):
            gt_im = _to_hwc(batch["images"][0, n_inputs + t])
            pr_im = _to_hwc(p_imgs[0, t])
            gt_r = float(batch["reward"][0, n_inputs + t].item())
            gt_d = float(batch["done"][0, n_inputs + t].item())
            pr_r = float(p_rews[0, t, 0].item())
            pr_d = float(torch.sigmoid(p_dones[0, t, 0]).item())
            axes[row, 0].imshow(gt_im)
            axes[row, 0].set_title(f"GT t+{t+1} | rew={gt_r:.2f}, done={gt_d:.0f}")
            axes[row, 0].axis("off")
            axes[row, 1].imshow(pr_im)
            axes[row, 1].set_title(f"Pred t+{t+1} | rew={pr_r:.2f}, done={pr_d:.2f}")
            axes[row, 1].axis("off")

        plt.tight_layout()
        gt_vs_pred_path = os.path.join(out_dir, f"{tag}_gt_vs_pred.png")
        plt.savefig(gt_vs_pred_path, dpi=120)
        plt.close(fig)

        # 2. Multimodal z diagnostic
        states_ctx = batch["states"][:, :n_inputs]
        images_ctx = batch["images"][:, :n_inputs]
        action_0 = batch["actions"][:, [n_inputs]]
        target_0 = batch["images"][:, [n_inputs]]

        st_enc = model.state_encoder(states_ctx.contiguous().view(1, -1))
        im_enc = model.img_encoder(images_ctx)
        tg_enc = model.target_img_encoder(target_0)
        hz = im_enc + st_enc.view(im_enc.size()) + tg_enc
        mu = model.latent_decoder(hz.view(1, -1)).view(1, 2, -1)[:, 0]

        p_post_1, _, _, _ = model.forward_step(states_ctx, images_ctx, action_0, z=mu)
        p_zero_1, _, _, _ = model.forward_step(
            states_ctx, images_ctx, action_0, z=torch.zeros(1, model.n_latent, device=device)
        )
        post_diff_5 = (p_post_1[0] - p_zero_1[0]).abs() * 5.0

        horizon_step = min(9, avail_steps - 1)
        prior_rollouts = []
        for _ in range(3):
            ri, _, _, _ = model.inference(
                batch, action=None, n_steps=horizon_step + 1, latent_std=1.0
            )
            prior_rollouts.append(ri[0, horizon_step])
        z_diff_5 = (prior_rollouts[0] - prior_rollouts[1]).abs() * 5.0

        fig2, axes2 = plt.subplots(4, 2, figsize=(14, 8.8))
        fig2.suptitle(f"{tag} — Latent z Diagnostics (t+1 posterior vs t+{horizon_step+1} prior samples)", fontsize=13)
        panels2 = [
            ("GT t+1", target_0[0, 0]),
            ("Posterior z=mu t+1", p_post_1[0]),
            ("Prior z=0 t+1", p_zero_1[0]),
            ("|Post - Zero| x5 (t+1)", post_diff_5),
            (f"Prior z~N(0,1) #1 (t+{horizon_step+1})", prior_rollouts[0]),
            (f"Prior z~N(0,1) #2 (t+{horizon_step+1})", prior_rollouts[1]),
            (f"Prior z~N(0,1) #3 (t+{horizon_step+1})", prior_rollouts[2]),
            (f"|Prior#1 - Prior#2| x5 (t+{horizon_step+1})", z_diff_5),
        ]
        for ax, (title, im_t) in zip(axes2.flat, panels2):
            ax.imshow(_to_hwc(im_t))
            ax.set_title(title)
            ax.axis("off")
        plt.tight_layout()
        multimodal_path = os.path.join(out_dir, f"{tag}_multimodal_z.png")
        plt.savefig(multimodal_path, dpi=120)
        plt.close(fig2)

        # 3. Action sensitivity grid (t+5 across 5 actions with same fixed z)
        act_steps = min(5, avail_steps)
        fixed_z = torch.randn(1, model.n_latent, device=device)
        fig3, axes3 = plt.subplots(2, 3, figsize=(15, 5.2))
        fig3.suptitle(f"{tag} — Action Sensitivity at t+{act_steps} (fixed z ~ N(0, 1))", fontsize=13)
        axes3.flat[0].imshow(ctx_img)
        axes3.flat[0].set_title("Context t=0")
        axes3.flat[0].axis("off")

        for act_id in range(5):
            st_cur = states_ctx.clone()
            im_cur = images_ctx.clone()
            act_t = torch.full((1, 1), act_id, dtype=torch.long, device=device)
            p_im, p_dn, p_rw = None, None, None
            for _ in range(act_steps):
                p_im, p_st, p_dn, p_rw = model.forward_step(st_cur, im_cur, act_t, z=fixed_z)
                st_cur = torch.cat([st_cur[:, 1:n_inputs], p_st.unsqueeze(1)], dim=1)
                im_cur = torch.cat([im_cur[:, 1:n_inputs], p_im.unsqueeze(1)], dim=1)
            ax = axes3.flat[act_id + 1]
            ax.imshow(_to_hwc(p_im[0]))
            ax.set_title(
                f"{ACTION_NAMES[act_id]} (t+{act_steps}) | rew={p_rw[0,0].item():.2f}, "
                f"done={torch.sigmoid(p_dn[0,0]).item():.2f}"
            )
            ax.axis("off")

        plt.tight_layout()
        actions_path = os.path.join(out_dir, f"{tag}_actions.png")
        plt.savefig(actions_path, dpi=120)
        plt.close(fig3)

        return {
            "gt_vs_pred": gt_vs_pred_path,
            "multimodal_z": multimodal_path,
            "actions": actions_path,
        }
    finally:
        model.train(was_training)


def _get_git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


class RunLogger:
    """Structured local logger writing config.json, metrics.jsonl, metrics.csv, and curves.png."""

    def __init__(
        self,
        run_dir: str,
        config: dict,
        use_wandb: bool = False,
        wandb_project: str = "highway_fm",
        run_name: Optional[str] = None,
    ) -> None:
        self.run_dir = run_dir
        self.rollouts_dir = os.path.join(run_dir, "rollouts")
        self.checkpoints_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.rollouts_dir, exist_ok=True)
        os.makedirs(self.checkpoints_dir, exist_ok=True)

        self.jsonl_path = os.path.join(self.run_dir, "metrics.jsonl")
        self.csv_path = os.path.join(self.run_dir, "metrics.csv")
        self.curves_path = os.path.join(self.run_dir, "curves.png")
        self.history: List[Dict[str, float]] = []
        self._fieldnames: List[str] = []

        meta = dict(config)
        meta["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        git_commit = _get_git_commit()
        if git_commit is not None:
            meta["git_commit"] = git_commit
        with open(os.path.join(self.run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)

        self._wandb_active = False
        if use_wandb and wandb is not None:
            wandb.init(project=wandb_project, name=run_name, config=meta)
            self._wandb_active = True

    def log_epoch(self, epoch: int, metrics: Dict[str, float]) -> None:
        record = {"epoch": epoch}
        for k, v in metrics.items():
            record[k] = float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
        self.history.append(record)

        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        new_keys = [k for k in record.keys() if k not in self._fieldnames]
        if new_keys or not os.path.exists(self.csv_path):
            self._fieldnames.extend(new_keys)
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames)
                writer.writeheader()
                for row in self.history:
                    writer.writerow(row)
        else:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames)
                writer.writerow(record)

        if self._wandb_active and wandb is not None:
            wandb.log(record)

    def _plot_series(self, ax, key: str, label: str, **kwargs) -> bool:
        xs, ys = [], []
        for row in self.history:
            if key in row and row[key] is not None and not (isinstance(row[key], float) and math.isnan(row[key])):
                xs.append(row["epoch"])
                ys.append(row[key])
        if xs:
            ax.plot(xs, ys, label=label, **kwargs)
            return True
        return False

    def plot_curves(self) -> Optional[str]:
        if not self.history:
            return None
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))

        # 1. Total & Image Loss
        ax = axes[0, 0]
        self._plot_series(ax, "train/loss", "train/loss")
        self._plot_series(ax, "val/loss", "val/loss")
        self._plot_series(ax, "train/loss_images", "train/img")
        self._plot_series(ax, "val/loss_images", "val/img")
        ax.set_title("Train / Val Loss")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=8)

        # 2. Sharpness & Car IoU
        ax = axes[0, 1]
        self._plot_series(ax, "val/sharpness/lap_ratio_t1", "lap_ratio t+1")
        self._plot_series(ax, "val/sharpness/lap_ratio_t10", "lap_ratio t+10")
        self._plot_series(ax, "val/sharpness/car_iou_t1", "car_iou t+1")
        self._plot_series(ax, "val/sharpness/car_iou_t10", "car_iou t+10")
        ax.set_title("Sharpness & Car IoU")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=8)

        # 3. Latent Health
        ax = axes[0, 2]
        self._plot_series(ax, "latent/mu_std", "mu_std")
        self._plot_series(ax, "latent/across_z1_pixel_std", "z1_pixel_std")
        self._plot_series(ax, "latent/post_vs_zero_mae", "post_vs_zero_mae")
        ax.set_title("Latent Health")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=8)

        # 4. Action Sensitivity
        ax = axes[1, 0]
        self._plot_series(ax, "action/across_action_img_std", "action_img_std")
        self._plot_series(ax, "action/across_action_state_std", "action_state_std")
        self._plot_series(ax, "action/across_action_rew_std", "action_rew_std")
        ax.set_title("Action Sensitivity")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=8)

        # 5. Reward MAE & Done F1
        ax = axes[1, 1]
        self._plot_series(ax, "val/reward_mae", "val/reward_mae")
        self._plot_series(ax, "val/done_f1", "val/done_f1")
        self._plot_series(ax, "val/loss_states", "val/loss_states")
        ax.set_title("Reward MAE / Done F1 / State Loss")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=8)

        # 6. Feature L2 Norms in hx
        ax = axes[1, 2]
        self._plot_series(ax, "latent/norm_img", "norm_img")
        self._plot_series(ax, "latent/norm_state", "norm_state")
        self._plot_series(ax, "latent/norm_action", "norm_action")
        self._plot_series(ax, "latent/norm_latent_mu", "norm_latent_mu")
        self._plot_series(ax, "latent/norm_latent_prior", "norm_latent_prior")
        ax.set_title("Feature L2 Norms in hx")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(self.curves_path, dpi=120)
        plt.close(fig)
        return self.curves_path

    def close(self) -> None:
        if self._wandb_active and wandb is not None:
            wandb.finish()
            self._wandb_active = False
