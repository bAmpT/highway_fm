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
from highway_fm.models.forward_model import ForwardModel
from highway_fm.utils.training import to_device

DEVICE = torch.device("cuda")
torch.manual_seed(0)

n_epochs = 100
data_path = "data/train_with_done.lmdb"

dataset = SampleDataset(data_path)
    
loader = DataLoader(dataset, batch_size=8, shuffle=True,
                    pin_memory=True, num_workers=4)

model = ForwardModel().to(DEVICE)
#model.load_state_dict(torch.load("models/forward_model_2.pth"))
model.train()

opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}

for epoch_ndx in range(n_epochs):
    for batch_ndx, sample in enumerate(loader):
        opt.zero_grad()
        sample = to_device(sample, DEVICE)
        
        start_idx = torch.randint(0, 20-3, (1,))
        pred_images, pred_states = model.forward_step(
            sample["states"][:,start_idx:start_idx+3], 
            sample["images"][:,start_idx:start_idx+3], 
            sample["actions"][:,[start_idx+3]]
        )
        gt_images, gt_states = sample["images"][:, start_idx+3][:,0], sample["states"][:, start_idx+3][:,0]
        # pred_images, pred_states, gt_images, gt_states = model(sample)
        if torch.any(sample["done"] == True, dim=1).any():
            print("done")
        
        # pred_images = pred_images.view(-1,*pred_images.shape[2:])
        # pred_states = pred_states.view(-1,*pred_states.shape[2:])
        # gt_images = gt_images.view(-1,*gt_images.shape[2:])
        # gt_states = gt_states.view(-1,*gt_states.shape[2:])
        
        loss_images = F.mse_loss(pred_images, gt_images, reduction='mean')
        loss_states = F.mse_loss(pred_states, gt_states, reduction='mean')
        loss = loss_images + loss_states
        
        #nn.utils.clip_grad_norm_(max_norm=1.0, parameters=model.parameters())
        loss.backward()
        opt.step()
        
        print(f"Epoch: {epoch_ndx} Batch {batch_ndx}: {loss.item():.4f} = {loss_images.item():.4f} + {loss_states.item():.4f}")
        
        if batch_ndx % 10 == 0:
            model.eval()
            select_action = 1
            with torch.no_grad():
                pred_images, pred_states = model.inference(sample, action=select_action, n_steps=50)
            for i in range(pred_images.shape[1]):
                # action = sample["actions"][0, [i]].item()
                action = select_action
                path = f"images/inference/{epoch_ndx}_{batch_ndx}"
                os.makedirs(path, exist_ok=True)
                plt.imsave(f"{path}/pred_{i}_{action}.png", pred_images[0, i].permute(1,2,0).detach().cpu().numpy()[:,:,2])
            model.train()
            
torch.save(model.state_dict(), "models/forward_model_tmp.pth")


# ACTIONS_ALL = {
#     0: 'LANE_LEFT',
#     1: 'IDLE',
#     2: 'LANE_RIGHT',
#     3: 'FASTER',
#     4: 'SLOWER'
# }