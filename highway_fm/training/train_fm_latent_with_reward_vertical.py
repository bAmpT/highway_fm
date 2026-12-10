import os
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gym
import highway_env
try:
    import wandb
except ImportError:
    wandb = None

from matplotlib import pyplot as plt

from torch.utils.data import Dataset, DataLoader, default_collate

from highway_fm.data.dataset import Sample, SampleDataset
from highway_fm.models.forward_model_latent_with_reward_vertical import ForwardModel
from highway_fm.utils.training import grad_norm, log_grad_norms, get_lr, to_device


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

n_epochs = 300
batch_size = 16
n_steps = 10
n_inputs = 3
beta = 1e-6
grad_clip = 0.1
latent_dropout = 0.5
epoch_ndx_start = 0
data_path = "data/train_vertical.lmdb"
resume_path = "data/models/forward_model_latent_with_reward_vertical_tmp.pth"
weight_decay = 0.001
warmup_iters = 500
lr_decay_iters = 1000000
base_lr = 1e-4
min_lr = 6e-5

config_keys = [k for k, v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
config = {k: globals()[k] for k in config_keys}
if wandb is not None:
    wandb.init(project="highway_fm", name="forward_model_latent_with_rewards_vertical", config=config)

dataset = SampleDataset(data_path, image_size=(576, 192))

loader = DataLoader(dataset, batch_size=batch_size, collate_fn=default_collate, shuffle=True,
                    pin_memory=True, num_workers=8)

model = ForwardModel().to(DEVICE)
if os.path.exists(resume_path):
    model.load_state_dict(torch.load(resume_path, map_location=DEVICE), strict=False)
model.train()

opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

os.makedirs("data/models", exist_ok=True)
iter_num = 0
for epoch_ndx in range(n_epochs):
    epoch_ndx = epoch_ndx_start + epoch_ndx
    for batch_ndx, sample in enumerate(loader):
        current_lr = get_lr(iter_num, warmup_iters, lr_decay_iters, base_lr, min_lr=min_lr)
        for param_group in opt.param_groups:
            param_group['lr'] = current_lr

        sample = to_device(sample, DEVICE)

        seq_len = sample["states"].shape[1]
        max_start = max(1, seq_len - n_inputs - n_steps + 1)
        start_idx = int(torch.randint(0, max_start, (1,)).item())

        (pred_images, pred_states, pred_dones, pred_reward), kld_loss = \
            model.forward(sample, n_steps=n_steps, start_idx=start_idx, latent_dropout=latent_dropout)

        index = start_idx + n_inputs
        gt_images, gt_states, gt_dones, gt_rewards = (
            sample["images"][:, index:index + n_steps],
            sample["states"][:, index:index + n_steps],
            sample["done"][:, index:index + n_steps].unsqueeze(-1).float(),
            sample["reward"][:, index:index + n_steps].unsqueeze(-1).float(),
        )

        weights = torch.arange(1, pred_images.shape[1] + 1).type_as(pred_images).view(1, -1, 1, 1, 1)
        loss_images = F.mse_loss(pred_images, gt_images, reduction='none')
        loss_images = (weights * loss_images).mean()
        loss_states = F.mse_loss(pred_states, gt_states, reduction='mean')
        loss_dones = F.binary_cross_entropy_with_logits(pred_dones, gt_dones, reduction='mean')
        loss_reward = F.mse_loss(pred_reward, gt_rewards, reduction='mean')

        loss = loss_images + loss_states + loss_dones + loss_reward + beta * kld_loss

        opt.zero_grad()
        if not math.isnan(loss.item()):
            loss.backward(retain_graph=False)

            if wandb is not None:
                logged_grad_norms = log_grad_norms(model, 2.0)
                wandb.log(logged_grad_norms)

            if not math.isnan(grad_norm(model).item()):
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

        print(f"Epoch: {epoch_ndx} Batch {batch_ndx}: {loss.item():.4f} = {loss_images.item():.5f} + {loss_states.item():.5f} + {loss_dones.item():.5f} + {loss_reward.item():.5f}")

        if wandb is not None:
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

        if batch_ndx == 0:
            model.eval()
            select_action = torch.randint(0, 5, (1,)).item()
            with torch.no_grad():
                pred_images, pred_states, pred_dones, pred_rewards = model.inference(sample, action=select_action, n_steps=30)
            for i in range(pred_images.shape[1]):
                action = select_action
                done = torch.sigmoid(pred_dones[0, i]).item()
                reward = pred_rewards[0, i].item()
                path = f"images/inference_latent_with_reward_vertical/{epoch_ndx}"
                os.makedirs(path, exist_ok=True)
                plt.imsave(f"{path}/pred_step={i}_action={action}_reward={reward:.02f}_done={done:.2f}.png", pred_images[0, i].clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy())
            model.train()

    if epoch_ndx % 10 == 0:
        torch.save(model.state_dict(), f"data/models/forward_model_latent_with_reward_vertical_epoch={epoch_ndx}.pth")

torch.save(model.state_dict(), "data/models/forward_model_latent_with_reward_vertical_final.pth")


# ACTIONS_ALL = {
#     0: 'LANE_LEFT',
#     1: 'IDLE',
#     2: 'LANE_RIGHT',
#     3: 'FASTER',
#     4: 'SLOWER'
# }