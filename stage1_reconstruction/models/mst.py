import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralAttention(nn.Module):
    """Channel-wise (Spectral) Self-Attention with depthwise convolution."""
    def __init__(self, dim):
        super(SpectralAttention, self).__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 0.5)  # learnable but start small
        
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=False)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        
        # Reshape to [B, C, H*W] for channel-wise attention
        q = q.reshape(b, c, -1)  # [B, C, N]
        k = k.reshape(b, c, -1)  # [B, C, N]
        v = v.reshape(b, c, -1)  # [B, C, N]
        
        # Normalize to prevent NaN
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        
        # Channel attention: [B, C, C] - very lightweight
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        
        out = attn @ v  # [B, C, N]
        out = out.reshape(b, c, h, w)
        out = self.project_out(out)
        return out


class FeedForward(nn.Module):
    """Simple Feed-Forward with depthwise conv and GELU."""
    def __init__(self, dim, mult=4):
        super(FeedForward, self).__init__()
        hidden = dim * mult
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class MSTBlock(nn.Module):
    """MST Transformer Block: LayerNorm + Spectral Attention + FFN."""
    def __init__(self, dim):
        super(MSTBlock, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SpectralAttention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim)

    def forward(self, x):
        b, c, h, w = x.shape
        
        # Pre-norm attention
        x_norm = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = x + self.attn(x_norm)
        
        # Pre-norm FFN
        x_norm = self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = x + self.ffn(x_norm)
        
        return x


class MST(nn.Module):
    """
    Masked Spectrogram Transformer (MST) adapted for RGB-to-HSI.
    Uses channel-wise (spectral) attention instead of spatial attention
    for memory efficiency and spectral reconstruction quality.
    """
    def __init__(self, in_ch=3, out_ch=31, dim=64, num_blocks=4):
        super(MST, self).__init__()
        
        self.embed = nn.Conv2d(in_ch, dim, kernel_size=3, padding=1)
        
        self.blocks = nn.Sequential(*[
            MSTBlock(dim) for _ in range(num_blocks)
        ])
        
        self.out_conv = nn.Conv2d(dim, out_ch, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.embed(x)
        x = self.blocks(x)
        x = self.out_conv(x)
        return torch.sigmoid(x)
