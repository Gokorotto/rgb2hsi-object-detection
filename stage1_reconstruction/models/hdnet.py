"""
Hierarchical Spectral Dynamics Network (HDNet)
Inspired by NTIRE CNN winners. Uses Hierarchical features and Spatial-Channel Attention.
"""
import torch
import torch.nn as nn

class SpatialChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1, padding=0, bias=True),
            nn.Sigmoid()
        )
        self.sa = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Channel Attention
        x = x * self.ca(x)
        # Spatial Attention
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        mean_out = torch.mean(x, dim=1, keepdim=True)
        sa_in = torch.cat([max_out, mean_out], dim=1)
        x = x * self.sa(sa_in)
        return x

class HDBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.attn = SpatialChannelAttention(dim)
        
    def forward(self, x):
        res = x
        x = self.act(self.conv1(x))
        x = self.conv2(x)
        x = self.attn(x)
        return res + x

class HDNet(nn.Module):
    """
    Hierarchical Spectral Dynamics Network for RGB-to-HSI reconstruction.
    """
    def __init__(self, in_ch=3, out_ch=31, dim=64, num_blocks=6):
        super().__init__()
        self.embed = nn.Conv2d(in_ch, dim, 3, padding=1)
        
        self.blocks = nn.Sequential(*[HDBlock(dim) for _ in range(num_blocks)])
        
        self.out_conv = nn.Conv2d(dim, out_ch, 3, padding=1)
        
    def forward(self, x):
        feat = self.embed(x)
        feat = self.blocks(feat)
        out = self.out_conv(feat)
        return torch.sigmoid(out)
