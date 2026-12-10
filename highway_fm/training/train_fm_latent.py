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

def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}

for epoch_ndx in range(n_epochs):
    for batch_ndx, sample in enumerate(loader):
        opt.zero_grad()
        sample = to_device(sample, DEVICE)
        
        start_idx = torch.randint(0, 20-3-1, (1,))
        
        z, kld_loss = model.get_latent(
            sample["images"][:,start_idx:start_idx+3], 
            sample["images"][:, start_idx+3],
            latent_dropout=0.5
        )
        pred_images, pred_states, pred_dones = model.forward_step(
            sample["states"][:,start_idx:start_idx+3], 
            sample["images"][:,start_idx:start_idx+3], 
            sample["actions"][:,[start_idx+3]],
            z
        )
        gt_images, gt_states, gt_dones = \
            sample["images"][:, start_idx+3][:,0], \
            sample["states"][:, start_idx+3][:,0], \
            sample["done"][:, start_idx+3][:,[0]].float()
              
        loss_images = F.mse_loss(pred_images, gt_images, reduction='mean')
        loss_states = F.mse_loss(pred_states, gt_states, reduction='mean')
        loss_dones = F.binary_cross_entropy_with_logits(pred_dones, gt_dones)
        loss = loss_images + loss_states + loss_dones + kld_loss
        
        #nn.utils.clip_grad_norm_(max_norm=1.0, parameters=model.parameters())
        loss.backward()
        opt.step()
        
        print(f"Epoch: {epoch_ndx} Batch {batch_ndx}: {loss.item():.4f} = {loss_images.item():.4f} + {loss_states.item():.4f} + {loss_dones.item():.4f}")
        
        if batch_ndx % 50 == 0:
            model.eval()
            select_action = torch.randint(0, 5, (1,)).item()
            with torch.no_grad():
                pred_images, pred_states, pred_dones = model.inference(sample, action=select_action, n_steps=50)
            for i in range(pred_images.shape[1]):
                action = select_action
                done = torch.sigmoid(pred_dones[0, i]).item()
                path = f"images/inference_latent/{epoch_ndx}/{batch_ndx}"
                os.makedirs(path, exist_ok=True)
                plt.imsave(f"{path}/pred_step={i}_action={action}_done={done:.2f}.png", pred_images[0, i].permute(1,2,0).detach().cpu().numpy()[:,:,2])
            model.train()
            
torch.save(model.state_dict(), "models/forward_model_latent_tmp.pth")


# ACTIONS_ALL = {
#     0: 'LANE_LEFT',
#     1: 'IDLE',
#     2: 'LANE_RIGHT',
#     3: 'FASTER',
#     4: 'SLOWER'
# }