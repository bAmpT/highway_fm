#%%
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import numpy as np
import highway_env
import gym
from dataclasses import dataclass
from matplotlib import pyplot as plt
import pygame
import sys
import time

from highway_fm.models.forward_model_latent_with_reward_unet import ForwardModel
from highway_fm.models.policy import Policy
from highway_fm.data.dataset import Sample 

class DeterministicDiscreteActionLinearPolicy(object):

    def __init__(self, theta, ob_space, ac_space):
        """
        dim_ob: dimension of observations
        n_actions: number of actions
        theta: flat vector of parameters
        """
        dim_ob = ob_space.shape[0]
        n_actions = ac_space.n
        assert len(theta) == (dim_ob + 1) * n_actions
        self.W = theta[0 : dim_ob * n_actions].reshape(dim_ob, n_actions)
        self.b = theta[dim_ob * n_actions : None].reshape(1, n_actions)

    def act(self, ob):
        """
        """
        y = ob.dot(self.W) + self.b
        a = y.argmax()
        return a

@torch.no_grad()
def predict_trajectory(states, images, actions, model, action_repeat=1):
    predictions = []
    z = torch.empty(states.shape[0], 1, 64, dtype=torch.float32).to(DEVICE)
    z.normal_(0.0, 1.0)
    for i in range(actions.shape[0]):
        for _ in range(action_repeat):
            action_ = actions[i].long().unsqueeze(0).to(DEVICE)
            pred_image, pred_state, pred_done, pred_reward = fm.forward_step(states, images, action_, z)
            states = torch.cat([states[:,1:n_inputs], pred_state.unsqueeze(1)], dim=1)
            images = torch.cat([images[:,1:n_inputs], pred_image.unsqueeze(1)], dim=1)
            predictions.append((pred_image, pred_state, pred_done, pred_reward))
    return tuple([torch.stack(pred, dim=1) for pred in zip(*predictions)])

def cem_planner(model, states, images, action_size, action_repeat=1, horizon=5, population=100, selection=10, iterations=10):
    assert selection < population//2, "Selection should be less than half of the population"
    
    states = states.expand(population, *states.shape[1:])
    images = images.expand(population, *images.shape[1:])
    
    action_mean = torch.zeros(horizon, 1, action_size)
    action_std = torch.ones(horizon, 1, action_size)
    
    for iter in range(iterations):
        # 1. Draw sample sequences of actions from a normal distribution
        actions = action_mean + action_std * torch.randn((horizon, population, action_size))
        actions_discrete = torch.argmax(actions, dim=-1)
        # actions = torch.clamp(actions, min=env.action_space.low.min(), max=env.action_space.high.max())
        pred_states = predict_trajectory(states.clone(), images.clone(), actions_discrete, model, action_repeat=action_repeat)
        
        # 2. Fit the distribution to the top-k performing sequences
        rewards = pred_states[-1]
        returns = rewards.sum(dim=1).squeeze()
        
        current_best_action = ACTIONS_ALL_INV[torch.argmax(action_mean[0].squeeze(dim=0), dim=-1).item()]
        #print(f"Iteration: {iter}, Return: {returns.mean().item():.2f}, Std: {returns.std().item():.2f}, Max: {returns.max().item():.2f}, Min: {returns.min().item():.2f}, Best action: {current_best_action}")
        
        _, best = returns.topk(selection, dim=0, largest=True, sorted=False)
        
        best_actions = actions[:, best] #F.one_hot(actions[:, best], action_size).float()
        
        action_mean = best_actions.mean(dim=1, keepdim=True)
        action_std = best_actions.std(dim=1, unbiased=False, keepdim=True)
        
    return torch.argmax(action_mean[0].squeeze(dim=0), dim=-1)
    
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
action_repeat = n_inputs = 3
for _ in range(n_inputs):
    obs, reward, done, truncated, info = env.step(action)
    img = env.render(mode="rgb_array")
    states.append(obs)
    images.append(img)
states = torch.tensor(states, dtype=torch.float32)[:,0].to(DEVICE).unsqueeze(0)
images = torch.stack([transform(image) for image in images]).to(DEVICE).unsqueeze(0)

print(obs.shape)
print(info)

fm = ForwardModel().to(DEVICE)
fm.load_state_dict(torch.load("data/models/forward_model_latent_with_reward_unet_sigmoid_n_steps=10-epochs=100.pth"))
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
ACTIONS_ALL_INV = {v: k for k, v in ACTIONS_ALL.items()}
action = None # IDLE
step = 0

# creating a running loop
while True:
    
    with torch.no_grad():
        # pred_images, pred_states, pred_dones = fm.inference(sample, action=select_action, n_steps=50)
        if action == None:
            # Run the planner on a sample transition
            action = cem_planner(fm, states, images, env.action_space.n, action_repeat=action_repeat, horizon=5, population=50, selection=3, iterations=10)
        
        # Execute the action in the environment
        action_ = torch.tensor(action.item(), dtype=torch.long).unsqueeze(0).to(DEVICE)
        
        z = torch.randn(1, 64, dtype=torch.float32).to(DEVICE)
        pred_image, pred_state, pred_done, pred_reward = fm.forward_step(states, images, action_, z)

    for _ in range(action_repeat):
        obs, reward, done, truncated, info = env.step(action.item())
        img = env.render(mode="rgb_array")
        
        states_ = torch.tensor(obs, dtype=torch.float32)[:,0].to(DEVICE).unsqueeze(0)
        images_ = transform(img).to(DEVICE).unsqueeze(0)
        
        states = torch.cat([states[:,1:n_inputs], states_.unsqueeze(1)], dim=1)
        images = torch.cat([images[:,1:n_inputs], images_.unsqueeze(1)], dim=1)
    
    # obs, reward, done, truncated, info = env.step(action.item())
    # img = env.render(mode="rgb_array")
    # state = torch.tensor(obs, dtype=torch.float32)[:,0].to(DEVICE).unsqueeze(0)
    # image = transform(img).to(DEVICE).unsqueeze(0)
          
    action = action.item()
    pred_reward = pred_reward.item()
    pred_done = torch.sigmoid(pred_done[0]).item()
    # obs, reward, done, truncated, info = env.step(action)
    print(f"ACTION: {ACTIONS_ALL_INV[action]}, PRED_REWARD: {pred_reward:.02f}, PRED_DONE: {pred_done:.1f}, DONE: {done:.1f}, REWARD: {reward:.02f},")
        
    # Reset action
    action = None #ACTIONS_ALL['IDLE'] # IDLE   
    
    step += 1
    time.sleep(0.1)
    
pygame.quit()
env.close()
