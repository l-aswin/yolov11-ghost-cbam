import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomCBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CustomCBAM, self).__init__()
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid_channel = nn.Sigmoid()

        # Spatial Attention
        # Add padding=kernel_size//2 to keep dimensions same
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=3, padding=kernel_size//2, bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x):
        # --- Channel Attention ---
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid_channel(avg_out + max_out) * x
        
        # --- Spatial Attention ---
        avg_s = torch.mean(out, dim=1, keepdim=True)
        max_s, _ = torch.max(out, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_s, max_s], dim=1)
        
        # FIX: Ensure spatial_map is ALWAYS defined
        spatial_map = self.conv_spatial(spatial_input)
        
        # Adaptive resize ONLY if dimensions differ (safety check)
        if spatial_map.shape[2:] != out.shape[2:]:
            spatial_map = F.interpolate(spatial_map, size=out.shape[2:], 
                                        mode='bilinear', align_corners=False)
        
        spatial_out = self.sigmoid_spatial(spatial_map)
        
        return out * spatial_out