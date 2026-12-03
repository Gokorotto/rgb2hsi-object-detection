"""Project Restormer implementation; not a replacement architecture."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class MDTA(nn.Module):
    """Multi-Dconv Head Transposed Self-Attention"""
    def __init__(self, channels, num_heads):
        super(MDTA, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(channels * 3, channels * 3, kernel_size=3, stride=1, padding=1, groups=channels * 3, bias=False)
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        out = out.reshape(b, c, h, w)
        out = self.project_out(out)
        return out

class GDFN(nn.Module):
    """Gated-Dconv Feed-Forward Network"""
    def __init__(self, channels, expansion_factor):
        super(GDFN, self).__init__()
        hidden_channels = int(channels * expansion_factor)
        self.project_in = nn.Conv2d(channels, hidden_channels * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(hidden_channels * 2, hidden_channels * 2, kernel_size=3, stride=1, padding=1, groups=hidden_channels * 2, bias=False)
        self.project_out = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class RestormerBlock(nn.Module):
    def __init__(self, channels, num_heads, expansion_factor):
        super(RestormerBlock, self).__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = MDTA(channels, num_heads)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = GDFN(channels, expansion_factor)

    def forward(self, x):
        b, c, h, w = x.shape
        # LayerNorm expects channel last
        x_ln = x.permute(0, 2, 3, 1).contiguous()
        
        # Attention
        res = self.norm1(x_ln).permute(0, 3, 1, 2).contiguous()
        x = x + self.attn(res)
        
        # FFN
        x_ln = x.permute(0, 2, 3, 1).contiguous()
        res = self.norm2(x_ln).permute(0, 3, 1, 2).contiguous()
        x = x + self.ffn(res)
        return x

class Restormer(nn.Module):
    """
    Restormer model adapted for RGB-to-HSI reconstruction.
    """
    def __init__(self, in_ch=3, out_ch=31, dim=64, num_blocks=4, num_heads=4, expansion_factor=2.66):
        super(Restormer, self).__init__()
        
        self.embed = nn.Conv2d(in_ch, dim, kernel_size=3, padding=1)
        
        self.blocks = nn.Sequential(*[
            RestormerBlock(dim, num_heads, expansion_factor) for _ in range(num_blocks)
        ])
        
        self.out_conv = nn.Conv2d(dim, out_ch, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.embed(x)
        x = self.blocks(x)
        x = self.out_conv(x)
        return torch.sigmoid(x)
