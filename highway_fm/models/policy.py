import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from highway_fm.utils.training import MLP
from highway_fm.models.forward_model_with_done import Encoder
   
class Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.n_inputs = 3
        self.n_pred = 20-self.n_inputs
        self.n_actions = 5
        
        self.hidden_channel = 256 
        self.hidden_dim = self.hidden_channel * 2 * 9
        
        self.action_decoder = MLP(self.hidden_dim, self.hidden_channel, self.n_actions, num_layers=3, slope=0.0, dropout=0.1)
        
    def forward(self, hx):
        action = self.action_decoder(hx)
        return action