import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import highway_env
import gym
from matplotlib import pyplot as plt

from torch.utils.data import Dataset, DataLoader

from highway_fm.data.dataset import Sample, SampleDataset
from highway_fm.models.forward_model_latent import ForwardModel
from highway_fm.utils.training import to_device

DEVICE = torch.device("cuda")
torch.manual_seed(0)

n_epochs = 300
batch_size = 64
data_path = "data/train_with_done.lmdb"

dataset = SampleDataset(data_path)
    
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                    pin_memory=True, num_workers=8)

model = ForwardModel().to(DEVICE)
# model.load_state_dict(torch.load("models/forward_model_latent_tmp.pth"), strict=False)
model.train()

opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0001)

for epoch_ndx in range(n_epochs):
    for batch_ndx, sample in enumerate(loader):
        opt.zero_grad()
        sample = to_device(sample, DEVICE)
        
        start_idx = int(torch.randint(0, 20 - 3, (1,)).item())
        (pred_images, pred_states, pred_dones, pred_rewards), kld_loss = model.forward_step(
            sample["states"][:, start_idx:start_idx + 3],
            sample["images"][:, start_idx:start_idx + 3],
            sample["actions"][:, [start_idx + 3]],
            target_image=sample["images"][:, [start_idx + 3]],
            latent_dropout=0.5,
        )
        gt_images, gt_states, gt_dones, gt_rewards = (
            sample["images"][:, start_idx + 3],
            sample["states"][:, start_idx + 3],
            sample["done"][:, [start_idx + 3]].float(),
            sample["reward"][:, [start_idx + 3]].float(),
        )
              
        loss_images = F.mse_loss(pred_images, gt_images, reduction='mean')
        loss_states = F.mse_loss(pred_states, gt_states, reduction='mean')
        loss_dones = F.binary_cross_entropy_with_logits(pred_dones, gt_dones)
        loss_rewards = F.mse_loss(pred_rewards, gt_rewards, reduction='mean')
        loss = loss_images + loss_states + loss_dones + loss_rewards + 1e-6 * kld_loss
        
        loss.backward()
        opt.step()
        
        print(f"Epoch: {epoch_ndx} Batch {batch_ndx}: {loss.item():.4f} = {loss_images.item():.4f} + {loss_states.item():.4f} + {loss_dones.item():.4f}")
        
        if batch_ndx % 50 == 0:
            model.eval()
            select_action = torch.randint(0, 5, (1,)).item()
            with torch.no_grad():
                pred_images, pred_states, pred_dones, _ = model.inference(sample, action=select_action, n_steps=50)
            for i in range(pred_images.shape[1]):
                action = select_action
                done = torch.sigmoid(pred_dones[0, i]).item()
                path = f"images/inference_latent/{epoch_ndx}/{batch_ndx}"
                os.makedirs(path, exist_ok=True)
                plt.imsave(f"{path}/pred_step={i}_action={action}_done={done:.2f}.png", pred_images[0, i].clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy())
            model.train()

os.makedirs("data/models", exist_ok=True)
torch.save(model.state_dict(), "data/models/forward_model_latent_tmp.pth")


# ACTIONS_ALL = {
#     0: 'LANE_LEFT',
#     1: 'IDLE',
#     2: 'LANE_RIGHT',
#     3: 'FASTER',
#     4: 'SLOWER'
# }