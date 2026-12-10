import argparse
import math
import os
import random
import time

from matplotlib import pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, default_collate

try:
    import wandb
except ImportError:
    wandb = None

from highway_fm.data.dataset import SampleDataset
from highway_fm.models.forward_model_latent_with_reward import (
    ForwardModel as BaseForwardModel,
)
from highway_fm.models.forward_model_latent_with_reward_unet import (
    ForwardModel as UNetForwardModel,
)
from highway_fm.utils.training import get_lr, grad_norm, log_grad_norms, to_device


def build_model(model_type: str, state_dim: int = 5) -> torch.nn.Module:
    if model_type == "unet":
        return UNetForwardModel(state_dim=state_dim)
    if model_type == "base":
        return BaseForwardModel()
    raise ValueError(f"Unknown model type: {model_type}")


def weighted_image_loss(pred_images: torch.Tensor, gt_images: torch.Tensor, fg_weight: float = 25.0) -> torch.Tensor:
    weights = 1.0 + fg_weight * (gt_images > 0.05).float()
    return (weights * (pred_images - gt_images).pow(2)).mean()


@torch.no_grad()
def evaluate_open_loop(model, val_loader, device, n_inputs: int, n_steps: int, pos_weight=None, fg_weight: float = 25.0):
    """Evaluate open-loop autoregressive rollout (matching CEM inference conditions)."""
    model.eval()
    totals = {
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
    n_batches = 0

    for sample in val_loader:
        sample = to_device(sample, device)
        eval_steps = sample["states"].shape[1] - n_inputs
        pred_images, pred_states, pred_dones, pred_rewards = model.inference(
            sample, action=None, n_steps=eval_steps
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
        n_batches += 1

    model.train()
    if n_batches == 0:
        return totals

    for k in ["loss", "loss_images", "loss_states", "loss_dones", "loss_reward", "reward_mae", "done_acc"]:
        totals[k] /= n_batches
    tp = totals["done_tp"]
    prec = tp / max(totals["done_pred_pos"], 1.0)
    rec = tp / max(totals["done_pos"], 1.0)
    totals["done_f1"] = 2 * prec * rec / max(prec + rec, 1e-8)
    return totals


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    use_wandb = (wandb is not None) and (not args.no_wandb)
    if use_wandb:
        wandb.init(project="highway_fm", name=args.run_name, config=vars(args))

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

    model = build_model(args.model, state_dim=state_dim).to(device)
    if args.resume and os.path.exists(args.resume):
        model.load_state_dict(torch.load(args.resume, map_location=device), strict=False)
        print(f"Resumed weights from {args.resume}")
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pos_weight = (
        torch.tensor([args.done_pos_weight], device=device)
        if args.done_pos_weight > 0
        else None
    )

    total_iters = max(1, args.epochs * len(train_loader))
    warmup_iters = args.warmup_iters
    lr_decay_iters = args.lr_decay_iters if args.lr_decay_iters > 0 else total_iters

    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    best_val_loss = float("inf")
    iter_num = 0

    print(
        f"Training {args.model} on {device} | train={train_len}, val={val_len}, "
        f"epochs={args.epochs}, batch_size={args.batch_size}, n_steps={args.n_steps}"
    )

    for epoch_ndx in range(args.epochs):
        t0 = time.time()
        epoch_loss = 0.0
        epoch_img = 0.0
        epoch_state = 0.0
        epoch_done = 0.0
        epoch_rew = 0.0
        n_batches = 0

        # Ramp up autoregressive rollout probability after warmup epochs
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

                if use_wandb and iter_num % 20 == 0:
                    wandb.log(log_grad_norms(model, 2.0))

            epoch_loss += loss.item()
            epoch_img += loss_images.item()
            epoch_state += loss_states.item()
            epoch_done += loss_dones.item()
            epoch_rew += loss_reward.item()
            n_batches += 1

            if use_wandb:
                wandb.log({
                    "iter": iter_num,
                    "lr": current_lr,
                    "epoch": epoch_ndx,
                    "train/loss": loss.item(),
                    "train/loss_images": loss_images.item(),
                    "train/loss_states": loss_states.item(),
                    "train/loss_dones": loss_dones.item(),
                    "train/loss_reward": loss_reward.item(),
                    "train/kld_loss": kld_loss.item(),
                })
            iter_num += 1

            if args.save_images and batch_ndx == 0 and (epoch_ndx % 10 == 0):
                model.eval()
                select_action = int(torch.randint(0, 5, (1,)).item())
                with torch.no_grad():
                    p_imgs, _, p_dones, p_rews = model.inference(
                        sample, action=select_action, n_steps=15
                    )
                path = f"images/inference_latent_with_reward/{epoch_ndx}"
                os.makedirs(path, exist_ok=True)
                for i in range(p_imgs.shape[1]):
                    done_p = torch.sigmoid(p_dones[0, i]).item()
                    rew_p = p_rews[0, i].item()
                    plt.imsave(
                        f"{path}/pred_step={i}_action={select_action}_reward={rew_p:.02f}_done={done_p:.2f}.png",
                        p_imgs[0, i].clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy(),
                    )
                model.train()

        dt = time.time() - t0
        avg_loss = epoch_loss / max(n_batches, 1)
        msg = (
            f"Epoch {epoch_ndx + 1:03d}/{args.epochs} ({dt:.1f}s, lr={current_lr:.2e}, ar={ar_prob:.2f}) | "
            f"train={avg_loss:.4f} (img={epoch_img/n_batches:.5f}, st={epoch_state/n_batches:.5f}, "
            f"done={epoch_done/n_batches:.5f}, rew={epoch_rew/n_batches:.5f})"
        )

        if val_loader is not None:
            val_metrics = evaluate_open_loop(
                model, val_loader, device, args.n_inputs, args.n_steps,
                pos_weight=pos_weight, fg_weight=args.fg_weight,
            )
            msg += (
                f" | val_ar={val_metrics['loss']:.4f} "
                f"(img={val_metrics['loss_images']:.5f}, st={val_metrics['loss_states']:.5f}, "
                f"rew_mae={val_metrics['reward_mae']:.4f}, done_f1={val_metrics['done_f1']:.3f})"
            )
            if use_wandb:
                wandb.log({f"val/{k}": v for k, v in val_metrics.items()})
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                torch.save(model.state_dict(), args.save_path)
                msg += " [BEST]"
        else:
            torch.save(model.state_dict(), args.save_path)

        print(msg, flush=True)

    final_path = args.save_path.replace(".pth", "_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"Saved best checkpoint to {args.save_path} and final checkpoint to {final_path}")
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
    parser.add_argument("--fg-weight", type=float, default=25.0, help="Extra weight on non-black foreground pixels.")
    parser.add_argument("--all-vehicles", action="store_true", help="Use all 5 vehicles (25-dim state) instead of ego only.")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split fraction.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument(
        "--save-path",
        default="data/models/forward_model_latent_with_reward_unet_best.pth",
        help="Output path for best model checkpoint.",
    )
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging.")
    parser.add_argument("--save-images", action="store_true", help="Save sample rollout PNGs periodically.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
