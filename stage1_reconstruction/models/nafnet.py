"""
NAFNet (Nonlinear Activation Free Network)
Adapted for RGB to HSI Spectral Reconstruction.

Key idea: No activation functions (ReLU/GELU). Uses SimpleGate
(element-wise multiplication) instead, which is surprisingly effective.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGate(nn.Module):
    """Split channels in half and multiply — replaces activation functions."""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SimplifiedChannelAttention(nn.Module):
    """Lightweight channel attention with global average pooling."""
    def __init__(self, channels):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, bias=True)

    def forward(self, x):
        return x * self.fc(self.pool(x))


class NAFBlock(nn.Module):
    """NAFNet building block: LayerNorm + DWConv + SimpleGate + Channel Attention."""
    def __init__(self, dim):
        super().__init__()
        # First branch: spatial mixing
        self.norm1 = nn.LayerNorm(dim)
        self.conv1 = nn.Conv2d(dim, dim * 2, 1, bias=False)          # expand
        self.dwconv = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2, bias=False)  # depthwise
        self.gate1 = SimpleGate()                                       # dim*2 -> dim
        self.ca = SimplifiedChannelAttention(dim)
        self.conv2 = nn.Conv2d(dim, dim, 1, bias=False)               # project back

        # Second branch: channel mixing
        self.norm2 = nn.LayerNorm(dim)
        self.conv3 = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.gate2 = SimpleGate()
        self.conv4 = nn.Conv2d(dim, dim, 1, bias=False)

        # Learnable scaling
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        # Spatial mixing
        res = x
        x_norm = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x_out = self.conv1(x_norm)
        x_out = self.dwconv(x_out)
        x_out = self.gate1(x_out)
        x_out = self.ca(x_out)
        x_out = self.conv2(x_out)
        x = res + x_out * self.beta

        # Channel mixing
        res = x
        x_norm = self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x_out = self.conv3(x_norm)
        x_out = self.gate2(x_out)
        x_out = self.conv4(x_out)
        x = res + x_out * self.gamma

        return x


class NAFNet(nn.Module):
    """
    Nonlinear Activation Free Network for RGB-to-HSI reconstruction.
    No ReLU, no GELU — just element-wise multiplication (SimpleGate).
    """
    def __init__(self, in_ch=3, out_ch=31, dim=64, num_blocks=8):
        super().__init__()

        self.embed = nn.Conv2d(in_ch, dim, 3, padding=1)

        self.body = nn.Sequential(*[NAFBlock(dim) for _ in range(num_blocks)])

        self.out_conv = nn.Conv2d(dim, out_ch, 3, padding=1)

    def forward(self, x):
        x = self.embed(x)
        x = self.body(x)
        x = self.out_conv(x)
        return torch.sigmoid(x)
