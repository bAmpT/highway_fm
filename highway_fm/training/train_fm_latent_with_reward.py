import argparse
import math
import os
import random
import shutil
import time
from typing import Dict, Optional, Tuple

from matplotlib import pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, default_collate

from highway_fm.data.dataset import SampleDataset
from highway_fm.models.forward_model_latent_with_reward import (
    ForwardModel as BaseForwardModel,
)
from highway_fm.models.forward_model_latent_with_reward_unet import (
    ForwardModel as UNetForwardModel,
)
from highway_fm.utils.logging import (
    RunLogger,
    compute_latent_and_action_metrics,
    compute_sharpness_metrics,
    save_rollout_visuals,
)
from highway_fm.utils.training import get_lr, grad_norm, to_device


def build_model(model_type: str, state_dim: int = 5, residual_image: bool = True) -> torch.nn.Module:
    if model_type == "unet":
        return UNetForwardModel(state_dim=state_dim, residual_image=residual_image)
    if model_type == "base":
        return BaseForwardModel()
    raise ValueError(f"Unknown model type: {model_type}")


def weighted_image_loss(
    pred_images: torch.Tensor, gt_images: torch.Tensor, fg_weight: float = 0.0
) -> torch.Tensor:
    if fg_weight <= 0.0:
        return F.mse_loss(pred_images, gt_images, reduction="mean")
    weights = 1.0 + fg_weight * (gt_images > 0.05).float()
    return (weights * (pred_images - gt_images).pow(2)).mean()


@torch.no_grad()
def evaluate_open_loop(
    model,
    val_loader,
    device,
    n_inputs: int,
    pos_weight=None,
    fg_weight: float = 0.0,
    latent_std: float = 1.0,
) -> Dict[str, float]:
    """Evaluate open-loop autoregressive rollout and perceptual sharpness metrics."""
    was_training = model.training
    model.eval()
    totals: Dict[str, float] = {
        "loss": 0.0,
        "loss_images": 0.0,
        "loss_states": 0.0,
        "loss_dones": 0.0,
        "loss_reward": 0.0,
        "reward_mae": 0.0,
        "done_acc": 0.0,
        "done_tp": 0.0,
        "done_pos": 0.0,
        "done_pred_pos": 0.0,
    }
    sharpness_sums: Dict[str, float] = {}
    n_batches = 0

    try:
        for sample in val_loader:
            sample = to_device(sample, device)
            eval_steps = sample["states"].shape[1] - n_inputs
            pred_images, pred_states, pred_dones, pred_rewards = model.inference(
                sample, action=None, n_steps=eval_steps, latent_std=latent_std
            )
            gt_images = sample["images"][:, n_inputs : n_inputs + eval_steps]
            gt_states = sample["states"][:, n_inputs : n_inputs + eval_steps]
            gt_dones = sample["done"][:, n_inputs : n_inputs + eval_steps].unsqueeze(-1).float()
            gt_rewards = sample["reward"][:, n_inputs : n_inputs + eval_steps].unsqueeze(-1).float()

            loss_images = weighted_image_loss(pred_images, gt_images, fg_weight=fg_weight)
            loss_states = F.mse_loss(pred_states, gt_states, reduction="mean")
            loss_dones = F.binary_cross_entropy_with_logits(
                pred_dones, gt_dones, pos_weight=pos_weight, reduction="mean"
            )
            loss_reward = F.mse_loss(pred_rewards, gt_rewards, reduction="mean")
            loss = loss_images + loss_states + loss_dones + loss_reward

            done_pred_bin = (torch.sigmoid(pred_dones) > 0.5).float()
            totals["loss"] += loss.item()
            totals["loss_images"] += loss_images.item()
            totals["loss_states"] += loss_states.item()
            totals["loss_dones"] += loss_dones.item()
            totals["loss_reward"] += loss_reward.item()
            totals["reward_mae"] += F.l1_loss(pred_rewards, gt_rewards, reduction="mean").item()
            totals["done_acc"] += (done_pred_bin == gt_dones).float().mean().item()
            totals["done_tp"] += ((done_pred_bin == 1) & (gt_dones == 1)).float().sum().item()
            totals["done_pos"] += (gt_dones == 1).float().sum().item()
            totals["done_pred_pos"] += (done_pred_bin == 1).float().sum().item()

            batch_sharp = compute_sharpness_metrics(gt_images, pred_images)
            for k, v in batch_sharp.items():
                sharpness_sums[k] = sharpness_sums.get(k, 0.0) + v

            n_batches += 1
    finally:
        model.train(was_training)

    if n_batches == 0:
        return totals

    for k in ["loss", "loss_images", "loss_states", "loss_dones", "loss_reward", "reward_mae", "done_acc"]:
        totals[k] /= n_batches
    for k, v in sharpness_sums.items():
        totals[k] = v / n_batches

    tp = totals["done_tp"]
    prec = tp / max(totals["done_pred_pos"], 1.0)
    rec = tp / max(totals["done_pos"], 1.0)
    totals["done_f1"] = 2 * prec * rec / max(prec + rec, 1e-8)
    return totals


def _select_diag_samples(dataset) -> Tuple[Optional[dict], Optional[dict]]:
    """Deterministically pick first non-crash and first crash sample from a dataset/subset."""
    noncrash = None
    crash = None
    for i in range(len(dataset)):
        s = dataset[i]
        has_done = bool(s["done"].any())
        if not has_done and noncrash is None:
            noncrash = s
        elif has_done and crash is None:
            crash = s
        if noncrash is not None and crash is not None:
            break
    if noncrash is None and len(dataset) > 0:
        noncrash = dataset[0]
    return noncrash, crash


def _run_diagnostics(
    model: torch.nn.Module,
    diag_noncrash: Optional[dict],
    diag_crash: Optional[dict],
    device: torch.device,
    rollouts_dir: str,
    tag: str,
    save_visuals: bool,
    latent_std: float,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    samples_to_eval = []
    if diag_noncrash is not None:
        samples_to_eval.append(("noncrash", diag_noncrash))
    if diag_crash is not None:
        samples_to_eval.append(("crash", diag_crash))

    if samples_to_eval:
        # Compute latent & action sensitivity averaged over available diagnostic samples
        per_sample_metrics = [
            compute_latent_and_action_metrics(model, s, device) for _, s in samples_to_eval
        ]
        all_keys = per_sample_metrics[0].keys()
        for k in all_keys:
            metrics[k] = sum(m[k] for m in per_sample_metrics) / len(per_sample_metrics)

        if save_visuals:
            for label, s in samples_to_eval:
                save_rollout_visuals(
                    model,
                    s,
                    device,
                    out_dir=rollouts_dir,
                    tag=f"{tag}_{label}",
                    latent_std=latent_std,
                )
    return metrics


def train(args: argparse.Namespace) -> None:
    if args.eval_only and not args.resume:
        raise ValueError("--eval-only requires --resume <checkpoint_path>")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    run_name = args.run_name or f"{args.model}_{int(time.time())}"
    run_dir = os.path.join(args.runs_dir, run_name)
    logger = RunLogger(
        run_dir=run_dir,
        config=vars(args),
        use_wandb=(not args.no_wandb),
        wandb_project="highway_fm",
        run_name=run_name,
    )

    full_dataset = SampleDataset(args.data_path, all_vehicles=args.all_vehicles)
    state_dim = full_dataset[0]["states"].shape[-1]
    total_len = len(full_dataset)
    val_len = max(1, int(total_len * args.val_split)) if total_len > 10 else 0
    train_len = total_len - val_len

    indices = list(range(total_len))
    rng = random.Random(args.seed)
    rng.shuffle(indices)
    train_dataset = Subset(full_dataset, indices[:train_len])
    val_dataset = Subset(full_dataset, indices[train_len:]) if val_len > 0 else None

    diag_source = val_dataset if val_dataset is not None else train_dataset
    diag_noncrash, diag_crash = _select_diag_samples(diag_source)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        collate_fn=default_collate,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
        num_workers=args.num_workers,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            collate_fn=default_collate,
            shuffle=False,
            pin_memory=(device.type == "cuda"),
            num_workers=args.num_workers,
        )
        if val_dataset is not None
        else None
    )

    model = build_model(
        args.model, state_dim=state_dim, residual_image=args.residual_image
    ).to(device)
    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"Checkpoint not found: {args.resume}")
        model.load_state_dict(
            torch.load(args.resume, map_location=device, weights_only=True),
            strict=False,
        )
        print(f"Loaded weights from {args.resume} (state_dim={state_dim}, residual_image={args.residual_image})")

    pos_weight = (
        torch.tensor([args.done_pos_weight], device=device)
        if args.done_pos_weight > 0
        else None
    )

    try:
        if args.eval_only:
            model.eval()
            eval_loader = val_loader if val_loader is not None else train_loader
            val_metrics = evaluate_open_loop(
                model,
                eval_loader,
                device,
                args.n_inputs,
                pos_weight=pos_weight,
                fg_weight=args.fg_weight,
                latent_std=args.latent_std,
            )
            diag_metrics = _run_diagnostics(
                model,
                diag_noncrash,
                diag_crash,
                device,
                rollouts_dir=logger.rollouts_dir,
                tag="eval",
                save_visuals=True,
                latent_std=args.latent_std,
            )
            log_record = {f"val/{k}": v for k, v in val_metrics.items()}
            log_record.update(diag_metrics)
            logger.log_epoch(0, log_record)
            print(
                f"[EVAL-ONLY] run={run_name} | val_loss={val_metrics['loss']:.4f} "
                f"img={val_metrics['loss_images']:.5f} st={val_metrics['loss_states']:.5f} "
                f"rew_mae={val_metrics['reward_mae']:.4f} done_f1={val_metrics['done_f1']:.3f} | "
                f"lap_t1={val_metrics.get('sharpness/lap_ratio_t1', 0.0):.3f} "
                f"lap_t10={val_metrics.get('sharpness/lap_ratio_t10', 0.0):.3f} "
                f"iou_t1={val_metrics.get('sharpness/fg_iou_t1', 0.0):.3f} "
                f"iou_t10={val_metrics.get('sharpness/fg_iou_t10', 0.0):.3f} | "
                f"mu_std={diag_metrics.get('latent/mu_std', 0.0):.3f} "
                f"z1_std={diag_metrics.get('latent/across_z1_pixel_std', 0.0):.5f} "
                f"act_img_std={diag_metrics.get('action/across_action_img_std', 0.0):.5f}",
                flush=True,
            )
            return

        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        total_iters = max(1, args.epochs * len(train_loader))
        warmup_iters = args.warmup_iters
        lr_decay_iters = args.lr_decay_iters if args.lr_decay_iters > 0 else total_iters

        os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
        best_val_loss = float("inf")
        iter_num = 0

        print(
            f"Training {args.model} ({run_name}) on {device} | train={train_len}, val={val_len}, "
            f"epochs={args.epochs}, batch_size={args.batch_size}, n_steps={args.n_steps}, "
            f"state_dim={state_dim}, residual_image={args.residual_image}"
        )

        for epoch_ndx in range(args.epochs):
            t0 = time.time()
            epoch_loss = 0.0
            epoch_img = 0.0
            epoch_state = 0.0
            epoch_done = 0.0
            epoch_rew = 0.0
            epoch_kld = 0.0
            n_batches = 0

            if args.ar_prob > 0.0 and epoch_ndx >= args.ar_warmup_epochs:
                ar_prob = args.ar_prob
            else:
                ar_prob = 0.0

            for batch_ndx, sample in enumerate(train_loader):
                current_lr = get_lr(iter_num, warmup_iters, lr_decay_iters, args.lr, min_lr=args.min_lr)
                for param_group in opt.param_groups:
                    param_group["lr"] = current_lr

                sample = to_device(sample, device)
                seq_len = sample["states"].shape[1]
                max_start = max(1, seq_len - args.n_inputs - args.n_steps + 1)
                start_idx = int(torch.randint(0, max_start, (1,)).item())
                use_ar = random.random() < ar_prob

                (pred_images, pred_states, pred_dones, pred_reward), kld_loss = model.forward(
                    sample,
                    n_steps=args.n_steps,
                    start_idx=start_idx,
                    latent_dropout=args.latent_dropout,
                    autoregressive=use_ar,
                )

                index = start_idx + args.n_inputs
                gt_images = sample["images"][:, index : index + args.n_steps]
                gt_states = sample["states"][:, index : index + args.n_steps]
                gt_dones = sample["done"][:, index : index + args.n_steps].unsqueeze(-1).float()
                gt_rewards = sample["reward"][:, index : index + args.n_steps].unsqueeze(-1).float()

                loss_images = weighted_image_loss(pred_images, gt_images, fg_weight=args.fg_weight)
                loss_states = F.mse_loss(pred_states, gt_states, reduction="mean")
                loss_dones = F.binary_cross_entropy_with_logits(
                    pred_dones, gt_dones, pos_weight=pos_weight, reduction="mean"
                )
                loss_reward = F.mse_loss(pred_reward, gt_rewards, reduction="mean")

                loss = (
                    args.w_image * loss_images
                    + args.w_state * loss_states
                    + args.w_done * loss_dones
                    + args.w_reward * loss_reward
                    + args.beta * kld_loss
                )

                opt.zero_grad()
                if not math.isnan(loss.item()):
                    loss.backward()
                    gn = grad_norm(model)
                    if not math.isnan(gn.item()):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                        opt.step()

                epoch_loss += loss.item()
                epoch_img += loss_images.item()
                epoch_state += loss_states.item()
                epoch_done += loss_dones.item()
                epoch_rew += loss_reward.item()
                epoch_kld += kld_loss.item()
                n_batches += 1
                iter_num += 1

            dt = time.time() - t0
            avg_loss = epoch_loss / max(n_batches, 1)
            epoch_record: Dict[str, float] = {
                "lr": current_lr,
                "ar_prob": ar_prob,
                "epoch_time_s": dt,
                "train/loss": avg_loss,
                "train/loss_images": epoch_img / max(n_batches, 1),
                "train/loss_states": epoch_state / max(n_batches, 1),
                "train/loss_dones": epoch_done / max(n_batches, 1),
                "train/loss_reward": epoch_rew / max(n_batches, 1),
                "train/kld_loss": epoch_kld / max(n_batches, 1),
            }

            msg = (
                f"Epoch {epoch_ndx + 1:03d}/{args.epochs} ({dt:.1f}s, lr={current_lr:.2e}, ar={ar_prob:.2f}) | "
                f"train={avg_loss:.4f} (img={epoch_record['train/loss_images']:.5f}, "
                f"st={epoch_record['train/loss_states']:.5f}, done={epoch_record['train/loss_dones']:.5f}, "
                f"rew={epoch_record['train/loss_reward']:.5f}, kld={epoch_record['train/kld_loss']:.2f})"
            )

            best_ckpt_path = os.path.join(logger.checkpoints_dir, "best.pth")
            latest_ckpt_path = os.path.join(logger.checkpoints_dir, "latest.pth")
            torch.save(model.state_dict(), latest_ckpt_path)

            if (epoch_ndx + 1) % args.save_every == 0:
                periodic_path = os.path.join(
                    logger.checkpoints_dir, f"epoch_{epoch_ndx + 1:03d}.pth"
                )
                torch.save(model.state_dict(), periodic_path)

            if val_loader is not None:
                val_metrics = evaluate_open_loop(
                    model,
                    val_loader,
                    device,
                    args.n_inputs,
                    pos_weight=pos_weight,
                    fg_weight=args.fg_weight,
                    latent_std=args.latent_std,
                )
                for k, v in val_metrics.items():
                    epoch_record[f"val/{k}"] = v

                msg += (
                    f" | val_ar={val_metrics['loss']:.4f} "
                    f"(img={val_metrics['loss_images']:.5f}, st={val_metrics['loss_states']:.5f}, "
                    f"rew_mae={val_metrics['reward_mae']:.4f}, done_f1={val_metrics['done_f1']:.3f}, "
                    f"lap_t1={val_metrics.get('sharpness/lap_ratio_t1', 0.0):.2f}, "
                    f"lap_t10={val_metrics.get('sharpness/lap_ratio_t10', 0.0):.2f})"
                )

                val_score = (
                    val_metrics["loss_images"]
                    + val_metrics["loss_states"]
                    + val_metrics["loss_reward"]
                    - 0.01 * val_metrics["done_f1"]
                )
                epoch_record["val/best_score"] = val_score
                if val_score < best_val_loss:
                    best_val_loss = val_score
                    torch.save(model.state_dict(), best_ckpt_path)
                    shutil.copy2(best_ckpt_path, args.save_path)
                    msg += " [BEST]"
            else:
                torch.save(model.state_dict(), best_ckpt_path)
                shutil.copy2(best_ckpt_path, args.save_path)

            save_viz_now = (
                args.viz_every > 0
                and ((epoch_ndx + 1) % args.viz_every == 0 or (epoch_ndx + 1) == args.epochs)
            )
            diag_metrics = _run_diagnostics(
                model,
                diag_noncrash,
                diag_crash,
                device,
                rollouts_dir=logger.rollouts_dir,
                tag=f"epoch_{epoch_ndx + 1:03d}",
                save_visuals=save_viz_now,
                latent_std=args.latent_std,
            )
            epoch_record.update(diag_metrics)
            msg += (
                f" | z1_std={diag_metrics.get('latent/across_z1_pixel_std', 0.0):.5f} "
                f"act_std={diag_metrics.get('action/across_action_img_std', 0.0):.5f}"
            )

            logger.log_epoch(epoch_ndx + 1, epoch_record)
            logger.plot_curves()
            print(msg, flush=True)

        final_path = args.save_path.replace(".pth", "_final.pth")
        torch.save(model.state_dict(), final_path)
        print(f"Saved best checkpoint to {args.save_path}, final to {final_path}, logs in {run_dir}")
    finally:
        logger.close()
        full_dataset.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train latent forward model with reward & done heads.")
    parser.add_argument("--data-path", default="data/train_clean.lmdb", help="Path to LMDB dataset.")
    parser.add_argument("--model", choices=["unet", "base"], default="unet", help="ForwardModel architecture.")
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--n-steps", type=int, default=10, help="Prediction horizon per batch.")
    parser.add_argument("--n-inputs", type=int, default=3, help="Number of context frames.")
    parser.add_argument("--lr", type=float, default=5e-4, help="Base learning rate.")
    parser.add_argument("--min-lr", type=float, default=5e-5, help="Minimum cosine-decayed learning rate.")
    parser.add_argument("--warmup-iters", type=int, default=100, help="Linear warmup iterations.")
    parser.add_argument("--lr-decay-iters", type=int, default=0, help="Cosine decay iterations (0 = total iters).")
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="AdamW weight decay.")
    parser.add_argument("--beta", type=float, default=1e-6, help="KL divergence loss weight.")
    parser.add_argument("--grad-clip", type=float, default=5.0, help="Gradient clipping norm.")
    parser.add_argument("--latent-dropout", type=float, default=0.5, help="Probability of prior latent sampling.")
    parser.add_argument("--ar-prob", type=float, default=0.5, help="Autoregressive rollout probability during training.")
    parser.add_argument("--ar-warmup-epochs", type=int, default=5, help="Epochs before enabling autoregressive rollout.")
    parser.add_argument("--done-pos-weight", type=float, default=5.0, help="BCE pos_weight for rare done=1 events.")
    parser.add_argument("--w-image", type=float, default=2.0, help="Weight for image MSE loss.")
    parser.add_argument("--w-state", type=float, default=1.0, help="Weight for state MSE loss.")
    parser.add_argument("--w-done", type=float, default=1.0, help="Weight for done BCE loss.")
    parser.add_argument("--w-reward", type=float, default=2.0, help="Weight for reward MSE loss.")
    parser.add_argument("--fg-weight", type=float, default=0.0, help="Extra weight on non-black foreground pixels.")
    parser.add_argument("--all-vehicles", action="store_true", help="Use all 5 vehicles (25-dim state) instead of ego only.")
    parser.add_argument("--latent-std", type=float, default=1.0, help="Prior std used for z during validation rollouts.")
    parser.add_argument(
        "--residual-image",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add last input frame before sigmoid when decoding pred_image.",
    )
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split fraction.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate --resume checkpoint and exit.")
    parser.add_argument("--run-name", default=None, help="Run directory name under --runs-dir.")
    parser.add_argument("--runs-dir", default="runs", help="Root directory for structured training logs.")
    parser.add_argument("--viz-every", type=int, default=5, help="Save rollout PNG grids every N epochs.")
    parser.add_argument("--save-every", type=int, default=10, help="Save periodic epoch checkpoint every N epochs.")
    parser.add_argument(
        "--save-path",
        default="data/models/forward_model_latent_with_reward_unet_best.pth",
        help="Output path for best model checkpoint.",
    )
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
