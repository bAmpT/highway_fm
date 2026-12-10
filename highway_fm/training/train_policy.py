#%%
import os
import torch
import torch.nn as nn
import numpy as np
import highway_env
import gym
from dataclasses import dataclass
from matplotlib import pyplot as plt

from highway_fm.models.forward_model_with_done import ForwardModel
from highway_fm.models.policy import Policy
from highway_fm.data.dataset import Sample 
    
#%%
env = gym.make("highway-v0")
env.configure({
    #"observation": { "type": "Kinematics", "vehicles_count": 10, "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"]},
    "policy_frequency": 10,
    "simulation_frequency": 10,
    "screen_height": 128,
    "screen_width": 576,
})

obs, info = env.reset()
print(obs.shape)
print(info)

DEVICE = torch.device("cuda")
torch.manual_seed(0)

fm = ForwardModel().to(DEVICE)
fm.load_state_dict(torch.load("models/forward_model_with_done.pth"))
fm.requires_grad_ = False
fm.eval()

model = Policy().to(DEVICE)
model.train()

opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

sample_index = 0
n_actions = 20
split = "train"
os.makedirs(f"data/{split}", exist_ok=True)

while sample_index < 10000:
    done = False
    step = 0
    
    action = 1 # IDLE
    while not done:
        action = np.random.randint(0, 5) if step % 15 == 14 else action
        obs, reward, done, truncated, info = env.step(action)

        img = env.render(mode="rgb_array")
        speed = info["speed"]
        action = info["action"]
        
        # Save sample to replay buffer
     
        if done:
            obs, info = env.reset()
                        
        step += 1
    
env.close()
# %%
