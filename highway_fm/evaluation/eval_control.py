#%%
import os
import torch
import torch.nn as nn
import torchvision.transforms as T
import numpy as np
import highway_env
import gym
from dataclasses import dataclass
from matplotlib import pyplot as plt
import pygame
import sys
import time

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

#####################################
DEVICE = torch.device("cuda")

scale = 2
transform = T.Compose([
    T.ToPILImage(),
    T.Resize((128//scale, 576//scale)),
    T.ToTensor(),
])
states = []
images = []
action = 1 # IDLE
n_inputs = 3
for _ in range(n_inputs):
    obs, reward, done, truncated, info = env.step(action)
    img = env.render(mode="rgb_array")
    states.append(obs)
    images.append(img)
states = torch.tensor(states, dtype=torch.float32)[:,0].to(DEVICE).unsqueeze(0)
images = torch.stack([transform(image) for image in images]).to(DEVICE).unsqueeze(0)

print(obs.shape)
print(info)

# from forward_model_latent_with_reward import ForwardModel
# fm = ForwardModel().to(DEVICE)
#fm.load_state_dict(torch.load("models/forward_model_latent_with_reward_sigmoid_final.pth"))

from highway_fm.models.forward_model_with_done import ForwardModel
fm = ForwardModel().to(DEVICE)
fm.load_state_dict(torch.load("data/models/forward_model_with_done.pth"))
fm.requires_grad_ = False
fm.eval()

pygame.init()
    
# creating display
display = pygame.display.set_mode((576, 128))

ACTIONS_ALL = {
    'LANE_LEFT': 0,
    'IDLE': 1,
    'LANE_RIGHT': 2,
    'FASTER': 3,
    'SLOWER': 4
}
action = 1 # IDLE
step = 0

# creating a running loop
while True:
        
    # creating a loop to check events that
    # are occurring
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
    
    keys = pygame.key.get_pressed()
        
    # than printing a string to output
    if keys[pygame.K_ESCAPE]:
        exit(0)
    if keys[pygame.K_r]:
        states = []
        images = []
        action = 1 # IDLE
        n_inputs = 3
        obs, info = env.reset()
        
        for _ in range(n_inputs):
            obs, reward, done, truncated, info = env.step(action)
            img = env.render(mode="rgb_array")
            states.append(obs)
            images.append(img)
        states = torch.tensor(states, dtype=torch.float32)[:,0].to(DEVICE).unsqueeze(0)
        images = torch.stack([transform(image) for image in images]).to(DEVICE).unsqueeze(0)
    if keys[pygame.K_RIGHT]:
        action = ACTIONS_ALL['FASTER']
    if keys[pygame.K_LEFT]:
        action = ACTIONS_ALL['SLOWER']
    if keys[pygame.K_UP]:
        action = ACTIONS_ALL['LANE_LEFT']
    if keys[pygame.K_DOWN]:
        action = ACTIONS_ALL['LANE_RIGHT']
        
    with torch.no_grad():
        # pred_images, pred_states, pred_dones = fm.inference(sample, action=select_action, n_steps=50)
        action_ = torch.tensor(action, dtype=torch.long).unsqueeze(0).to(DEVICE)
        z = torch.randn(1, 64, dtype=torch.float32).to(DEVICE)
        pred_image, pred_state, pred_done, pred_reward = fm.forward_step(states, images, action_, z)

    states = torch.cat([states[:,1:n_inputs], pred_state.unsqueeze(1)], dim=1)
    images = torch.cat([images[:,1:n_inputs], pred_image.unsqueeze(1)], dim=1)
          
    done = torch.sigmoid(pred_done[0]).item()
    reward = pred_reward[0].item()
    # obs, reward, done, truncated, info = env.step(action)
    print(f"ACTION: {action}, DONE: {done:.1f}, REWARD: {reward:.2f}")
    
    raster = np.flipud(pred_image[0].permute(1,2,0).cpu().numpy())
    
    surf = pygame.surfarray.make_surface(raster*255)
    surf = pygame.transform.rotate(surf, 90)
    surf = pygame.transform.scale2x(surf)
    display.blit(surf, (0, 0))
    pygame.display.update()
        
    # Reset action
    action = ACTIONS_ALL['IDLE'] # IDLE   
    
    step += 1
    time.sleep(0.1)
    
pygame.quit()
env.close()
