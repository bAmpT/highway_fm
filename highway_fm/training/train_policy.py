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
from highway_fm.data.buffer import Buffer
from highway_fm.data.dataset import Sample 
    
#%%
env = gym.make("highway-v0", disable_env_checker=True)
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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

fm = ForwardModel().to(DEVICE)
fm.load_state_dict(torch.load("data/models/forward_model_with_done.pth", map_location=DEVICE))
fm.requires_grad_(False)
fm.eval()

model = Policy().to(DEVICE)
model.train()

opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
replay_buffer = Buffer(max_size=10000)

sample_index = 0
max_samples = 10000

try:
    while sample_index < max_samples:
        done = False
        truncated = False
        step = 0

        action = 1  # IDLE
        while not (done or truncated) and sample_index < max_samples:
            action = int(np.random.randint(0, 5)) if step % 15 == 14 else action
            obs, reward, done, truncated, info = env.step(action)

            img = env.render(mode="rgb_array")
            speed = info["speed"]
            action = info.get("action", action)

            replay_buffer.add((obs, img, action, reward, done, speed))
            sample_index += 1

            if done or truncated:
                obs, info = env.reset()

            step += 1
finally:
    env.close()
# %%
