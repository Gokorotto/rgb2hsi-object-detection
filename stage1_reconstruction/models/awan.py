"""
AWAN (Attention-based Weighted Aggregation Network)
Simplified and adapted for RGB to HSI Spectral Reconstruction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(out)
        return self.sigmoid(out)

class DualAttentionBlock(nn.Module):
    """Channel and Spatial Attention block with residual connection."""
    def __init__(self, dim):
        super(DualAttentionBlock, self).__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.ca = ChannelAttention(dim)
        self.sa = SpatialAttention()
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        res = x
        out = self.conv1(x)
        out = self.relu(out)
        
        # Dual Attention
        out = out * self.ca(out)
        out = out * self.sa(out)
        
        out = self.conv2(out)
        out = out + res
        return self.relu(out)

class AWAN(nn.Module):
    """
    Attention-based Weighted Aggregation Network (AWAN) adapted for thesis.
    Uses Dual Attention Blocks for high fidelity spectral recovery.
    """
    def __init__(self, in_ch=3, out_ch=31, base=64, num_blocks=8):
        super(AWAN, self).__init__()
        
        # Initial feature extraction
        self.head = nn.Conv2d(in_ch, base, kernel_size=3, padding=1)
        
        # Dual Attention blocks
        self.body = nn.Sequential(*[DualAttentionBlock(base) for _ in range(num_blocks)])
        
        # Aggregation layer
        self.agg = nn.Conv2d(base, base, kernel_size=3, padding=1)
        
        # Output mapping
        self.tail = nn.Sequential(
            nn.Conv2d(base, base, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, out_ch, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.head(x)
        res = x
        x = self.body(x)
        x = self.agg(x)
        x = x + res
        x = self.tail(x)
        return x
