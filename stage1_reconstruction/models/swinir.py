"""
SwinIR — Swin Transformer for Image Restoration
Adapted for RGB to HSI Spectral Reconstruction.

Uses shifted window multi-head self-attention (W-MSA / SW-MSA)
for efficient local attention with cross-window connectivity.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowAttention(nn.Module):
    """Window-based Multi-Head Self-Attention with relative position bias."""
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Compute relative position index
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

    def forward(self, x):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.window_size * self.window_size, self.window_size * self.window_size, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return x


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=8, shift_size=0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)  # B, H, W, C

        shortcut = x

        # Cyclic shift
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        # Partition windows
        x_windows = window_partition(x, self.window_size)

        # W-MSA / SW-MSA
        attn_windows = self.attn(self.norm1(x_windows))

        # Merge windows
        x = window_reverse(attn_windows, self.window_size, H, W)

        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))

        return x.permute(0, 3, 1, 2)  # B, C, H, W


class RSTB(nn.Module):
    """Residual Swin Transformer Block — a group of Swin blocks + residual conv."""
    def __init__(self, dim, num_heads, num_blocks=4, window_size=8):
        super().__init__()
        blocks = []
        for i in range(num_blocks):
            shift = 0 if (i % 2 == 0) else window_size // 2
            blocks.append(SwinTransformerBlock(dim, num_heads, window_size, shift))
        self.blocks = nn.Sequential(*blocks)
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return x + self.conv(self.blocks(x))


class SwinIR(nn.Module):
    """
    SwinIR adapted for RGB-to-HSI reconstruction.
    Window-based local attention with shifted windows for cross-window info.
    """
    def __init__(self, in_ch=3, out_ch=31, dim=64, num_heads=4, num_rstb=4, window_size=8):
        super().__init__()

        self.embed = nn.Conv2d(in_ch, dim, 3, padding=1)

        self.body = nn.Sequential(*[
            RSTB(dim, num_heads, num_blocks=2, window_size=window_size)
            for _ in range(num_rstb)
        ])
        self.body_conv = nn.Conv2d(dim, dim, 3, padding=1)

        self.out_conv = nn.Conv2d(dim, out_ch, 3, padding=1)

    def forward(self, x):
        feat = self.embed(x)
        feat = feat + self.body_conv(self.body(feat))
        out = self.out_conv(feat)
        return torch.sigmoid(out)
