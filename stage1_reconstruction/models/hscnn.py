"""
HSCNN model definition (existing architecture).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Convolution + BN + activation."""

    def __init__(self, in_ch, out_ch, ks=3, act=nn.ReLU):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, ks, padding=ks // 2)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = act()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Residual block used inside HSCNN bottleneck."""

    def __init__(self, ch):
        super().__init__()
        self.conv1 = ConvBlock(ch, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(ch)
        self.act = nn.ReLU()

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn2(self.conv2(out))
        return self.act(out + x)


class HSCNN(nn.Module):
    """
    Original HSCNN architecture.

    Args:
        in_ch: Number of input channels (RGB -> 3).
        out_ch: Number of spectral bands to predict.
        base: Base feature size.
        num_res: Number of residual blocks in bottleneck.
    """

    def __init__(self, in_ch=3, out_ch=31, base=64, num_res=4):
        super().__init__()
        # encoder
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        # bottleneck residuals
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(base * 4) for _ in range(num_res)]
        )
        # decoder
        self.up3 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec3 = ConvBlock(base * 4, base * 2)
        self.up2 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec2 = ConvBlock(base * 2, base)
        self.out_conv = nn.Conv2d(base, out_ch, kernel_size=3, padding=1)

    def forward(self, x):
        # assume x size divisible by 4
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        r = self.res_blocks(e3)
        u3 = self.up3(r)
        u3 = torch.cat([u3, e2], dim=1)
        d3 = self.dec3(u3)
        u2 = self.up2(d3)
        u2 = torch.cat([u2, e1], dim=1)
        d2 = self.dec2(u2)
        out = torch.sigmoid(self.out_conv(d2))
        return out









