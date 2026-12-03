"""
ConvMixer Model
A simple entirely convolutional network (MLP-Mixer paradigm).
"""
import torch
import torch.nn as nn

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x

class ConvMixer(nn.Module):
    """
    ConvMixer for RGB-to-HSI.
    Uses Patch Embedding followed by Depthwise (Spatial) and Pointwise (Channel) mixings.
    """
    def __init__(self, in_ch=3, out_ch=31, dim=64, depth=8, kernel_size=7):
        super().__init__()
        
        # Patch embedding (patch_size=1 used to preserve resolution for image-to-image)
        self.embed = nn.Sequential(
            nn.Conv2d(in_ch, dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm2d(dim)
        )
        
        # Mixing blocks
        blocks = []
        for _ in range(depth):
            blocks.append(
                nn.Sequential(
                    # Spatial Mixing (Depthwise)
                    Residual(nn.Sequential(
                        nn.Conv2d(dim, dim, kernel_size, groups=dim, padding="same"),
                        nn.GELU(),
                        nn.BatchNorm2d(dim)
                    )),
                    # Channel Mixing (Pointwise)
                    nn.Conv2d(dim, dim, kernel_size=1),
                    nn.GELU(),
                    nn.BatchNorm2d(dim)
                )
            )
        self.blocks = nn.Sequential(*blocks)
        
        # Output projection
        self.out_conv = nn.Conv2d(dim, out_ch, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.embed(x)
        x = self.blocks(x)
        x = self.out_conv(x)
        return torch.sigmoid(x)
