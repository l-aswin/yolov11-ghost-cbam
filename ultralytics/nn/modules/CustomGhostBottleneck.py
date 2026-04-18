import torch
import torch.nn as nn
import torch.nn.functional as F
from .block import GhostModule

class CustomGhostBottleneck(nn.Module):
    def __init__(self, c1, c2, n=1, s=1): 
        super().__init__()
        c_ = c2 // 2 
        
        # Main Path: Reduces channels from c1 to c2
        self.conv = nn.Sequential(
            GhostModule(c1, c_, 3, s), 
            GhostModule(c_, c2, 3, 1) if n > 0 else nn.Identity()
        )
        
        # FIX: Shortcut MUST project channels if c1 != c2 or stride != 1
        self.shortcut = nn.Sequential(
            nn.Conv2d(c1, c2, 1, s, 0, bias=False),
            nn.BatchNorm2d(c2)
        ) if (s != 1 or c1 != c2) else nn.Identity()

    def forward(self, x):
        # Now both paths output c2 (128) channels, allowing the addition
        return self.conv(x) + self.shortcut(x)