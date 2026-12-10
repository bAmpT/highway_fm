import numpy as np
import torch


class Buffer(object):
    """Description: Replay buffer for storing experiences and sampling batches for training."""
    def __init__(self) -> None:
        self.buffer = []
    
    def add(self, sample):
        pass
    
    def sample(self, batch_size):
        pass
    
    def count(self):
        pass