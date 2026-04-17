import torch
from torch import nn
from torch.nn import functional as F
import os

class HARModel(nn.Module):

    def __init__(self):
        super(HARModel, self).__init__()

        self.fc1 = torch.nn.Linear(40, 64)
        self.fc2 = torch.nn.Linear(64, 32)
        self.fc3 = torch.nn.Linear(32, 16)
        self.fc4 = torch.nn.Linear(16, 12)

    def forward(self, x):
        
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        activity_prediction = self.fc4(x)
        
        return activity_prediction


class HARModelCNN(nn.Module):

    def __init__(self):
        super(HARModelCNN, self).__init__()

        self.cnn1 = nn.Sequential(
            nn.Conv2d(40, 128, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # nn.MaxPool2d(4, stride=1 ,padding=0)
            )
        
        self.cnn2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1,stride=1,padding=0),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # nn.MaxPool2d(4, stride=1, padding=1)
            )
        
        self.fc1 = torch.nn.Linear(256, 12)
        self.fc2 = torch.nn.Linear(128, 64)
        self.fc3 = torch.nn.Linear(64, 12)

    def forward(self, x):

        # print("original input shape: ", x.shape)
        x = x.unsqueeze(1)  # [100, 1, 40] -> [batch_size, 1, height, width]
        x = x.unsqueeze(2)  # [100, 1, 1, 40]
        x = x.permute(0, 3, 1, 2)
        # print("input shape after reshaping: ", x.shape)
        x = self.cnn1(x)
        # print("input shape after 1st CNN: ", x.shape)
        x = self.cnn2(x)
        # print("input shape after 2nd CNN: ", x.shape)
        x = x.squeeze(3)
        x = x.squeeze(2)
        # print("input shape before passing to FC: ", x.shape)
        activity_prediction = self.fc1(x)
        
        return activity_prediction
    