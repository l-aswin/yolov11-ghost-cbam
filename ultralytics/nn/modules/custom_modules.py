# In ultralytics/nn/modules/custom_modules.py
import torch.nn as nn

class CustomBlock(nn.Module):
    """Custom block example."""
    def __init__(self, c1, c2): # c1: input channels, c2: output channels
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(c1, c2, 3, 1, 1),
            nn.BatchNorm2d(c2),
            nn.ReLU()
        )

    def forward(self, x):
        return self.layers(x)
