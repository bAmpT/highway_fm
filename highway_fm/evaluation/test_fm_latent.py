import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import highway_env
import gym
from matplotlib import pyplot as plt

from torch.utils.data import Dataset, DataLoader, default_collate

from highway_fm.data.dataset import Sample, SampleDataset
from highway_fm.models.forward_model_latent import ForwardModel
from highway_fm.utils.training import to_device

DEVICE = torch.device("cuda")
torch.manual_seed(0)

n_epochs = 300
batch_size = 64
data_path = "data/train_with_done.lmdb"

dataset = SampleDataset(data_path)
    
loader = DataLoader(dataset, batch_size=batch_size, collate_fn=default_collate, shuffle=True,
                    pin_memory=True, num_workers=8)

model = ForwardModel().to(DEVICE)
model.load_state_dict(torch.load("data/models/forward_model_latent_tmp.pth"))
model.eval()

def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}

for epoch_ndx in range(n_epochs):
    for batch_ndx, sample in enumerate(loader):
        sample = to_device(sample, DEVICE)
              
        if batch_ndx % 10 == 0:
            model.eval()
            select_action = torch.randint(0, 5, (1,)).item()
            
            with torch.no_grad():
                for j in range(5):
                    pred_images, pred_states, pred_dones = model.inference(sample, action=select_action, n_steps=50)
                    for i in range(pred_images.shape[1]):
                        action = select_action
                        done = torch.sigmoid(pred_dones[0, i]).item()
                        path = f"images/inference_latent/epoch_{epoch_ndx}/batch_{batch_ndx}/z_{j}"
                        os.makedirs(path, exist_ok=True)
                        plt.imsave(f"{path}/pred_step={i}_action={action}_done={done:.2f}.png", pred_images[0, i].permute(1,2,0).detach().cpu().numpy()[:,:,2])
            
torch.save(model.state_dict(), "models/forward_model_latent_tmp.pth")


# ACTIONS_ALL = {
#     0: 'LANE_LEFT',
#     1: 'IDLE',
#     2: 'LANE_RIGHT',
#     3: 'FASTER',
#     4: 'SLOWER'
# }