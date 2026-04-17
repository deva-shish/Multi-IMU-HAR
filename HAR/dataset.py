import os
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class dataset(Dataset):

    def __init__(self, input_data, ground_truth):
        
        self.x = torch.from_numpy(input_data[:, 0:])
        self.y = torch.from_numpy(ground_truth)

    def __len__(self):
        return len(self.x)   

    def __getitem__(self, idx): 
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        return self.x[idx], self.y[idx]
