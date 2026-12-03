"""
Uformer: U-Net + Swin Transformer hybrid model for RGB -> HSI reconstruction.
Based on Uformer architecture with window-based self-attention.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class WindowAttention(nn.Module):
    """Window-based Multi-head Self Attention (W-MSA)"""
    
    def __init__(self, dim, window_size=8, num_heads=4, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Reshape to windows
        x = x.view(B, C, H // self.window_size, self.window_size, 
                   W // self.window_size, self.window_size)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()  # B, nH, nW, ws, ws, C
        x = x.view(-1, self.window_size * self.window_size, C)  # (B*nH*nW, ws*ws, C)
        
        # Self-attention
        qkv = self.qkv(x).reshape(-1, self.window_size * self.window_size, 3, 
                                   self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # 3, B*nH*nW, num_heads, ws*ws, head_dim
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        x = (attn @ v).transpose(1, 2).reshape(-1, self.window_size * self.window_size, C)
        x = self.proj(x)
        
        # Reshape back
        x = x.view(B, H // self.window_size, W // self.window_size, 
                   self.window_size, self.window_size, C)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        x = x.view(B, C, H, W)
        
        return x


class TransformerBlock(nn.Module):
    """Transformer block with window attention and MLP"""
    
    def __init__(self, dim, window_size=8, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim)
        )
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Layer norm + attention
        x_norm = x.permute(0, 2, 3, 1).contiguous()  # B, H, W, C
        x_norm = self.norm1(x_norm)
        x_norm = x_norm.permute(0, 3, 1, 2).contiguous()  # B, C, H, W
        x = x + self.attn(x_norm)
        
        # Layer norm + MLP
        x_norm = x.permute(0, 2, 3, 1).contiguous()  # B, H, W, C
        x_norm = self.norm2(x_norm)
        x_norm = self.mlp(x_norm)
        x_norm = x_norm.permute(0, 3, 1, 2).contiguous()  # B, C, H, W
        x = x + x_norm
        
        return x


class ConvBlock(nn.Module):
    """Convolution block with optional normalization"""
    
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, use_norm=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=not use_norm)
        if use_norm:
            self.norm = nn.BatchNorm2d(out_ch)
        else:
            self.norm = nn.Identity()
        self.act = nn.GELU()
        
    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class UformerBlock(nn.Module):
    """Uformer block: Conv + Transformer + Conv"""
    
    def __init__(self, dim, window_size=8, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        self.conv1 = ConvBlock(dim, dim)
        self.transformer = TransformerBlock(dim, window_size, num_heads, mlp_ratio)
        self.conv2 = ConvBlock(dim, dim)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.transformer(x)
        x = self.conv2(x)
        return x


class Uformer(nn.Module):
    """
    Uformer: U-Net architecture with Swin Transformer blocks.
    
    Args:
        in_ch: Number of input channels (RGB -> 3)
        out_ch: Number of output channels (HSI bands -> 7)
        base: Base number of channels
        window_size: Window size for window attention
        num_heads: Number of attention heads
        depths: Number of transformer blocks at each level
    """
    
    def __init__(self, in_ch=3, out_ch=31, base=64, window_size=8, 
                 num_heads=4, depths=[2, 2, 2, 2]):
        super().__init__()
        
        # Initial projection
        self.embed = ConvBlock(in_ch, base, kernel_size=3, padding=1)
        
        # Encoder
        self.enc1 = self._make_layer(base, base * 2, depths[0], window_size, num_heads)
        self.enc2 = self._make_layer(base * 2, base * 4, depths[1], window_size, num_heads)
        self.enc3 = self._make_layer(base * 4, base * 8, depths[2], window_size, num_heads)
        self.enc4 = self._make_layer(base * 8, base * 8, depths[3], window_size, num_heads)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            *[UformerBlock(base * 8, window_size, num_heads) for _ in range(depths[3])]
        )
        
        # Decoder (input channels account for skip connections)
        self.dec4 = self._make_layer(base * 8 + base * 8, base * 8, depths[3], window_size, num_heads)
        self.dec3 = self._make_layer(base * 8 + base * 8, base * 4, depths[2], window_size, num_heads)
        self.dec2 = self._make_layer(base * 4 + base * 4, base * 2, depths[1], window_size, num_heads)
        self.dec1 = self._make_layer(base * 2 + base * 2, base, depths[0], window_size, num_heads)
        
        # Output projection
        self.out_conv = nn.Conv2d(base, out_ch, kernel_size=1)
        
        # Downsampling and upsampling
        self.down = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
    def _make_layer(self, in_ch, out_ch, num_blocks, window_size, num_heads):
        """Create a layer with downsampling, transformer blocks, and channel change"""
        layers = []
        if in_ch != out_ch:
            layers.append(ConvBlock(in_ch, out_ch, kernel_size=1, padding=0))
        for _ in range(num_blocks):
            layers.append(UformerBlock(out_ch, window_size, num_heads))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # Encoder
        x0 = self.embed(x)  # base
        
        x1 = self.enc1(x0)  # base -> base*2
        x1_down = self.down(x1)
        
        x2 = self.enc2(x1_down)  # base*2 -> base*4
        x2_down = self.down(x2)
        
        x3 = self.enc3(x2_down)  # base*4 -> base*8
        x3_down = self.down(x3)
        
        x4 = self.enc4(x3_down)  # base*8 -> base*8
        x4_down = self.down(x4)
        
        # Bottleneck
        x_bottleneck = self.bottleneck(x4_down)
        
        # Decoder with skip connections
        x = self.up(x_bottleneck)
        # Pad if needed
        diffY = x4.size()[2] - x.size()[2]
        diffX = x4.size()[3] - x.size()[3]
        if diffY != 0 or diffX != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x4, x], dim=1)
        x = self.dec4(x)  # base*8 + base*8 -> base*8
        
        x = self.up(x)
        diffY = x3.size()[2] - x.size()[2]
        diffX = x3.size()[3] - x.size()[3]
        if diffY != 0 or diffX != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x3, x], dim=1)
        x = self.dec3(x)  # base*8 + base*8 -> base*4
        
        x = self.up(x)
        diffY = x2.size()[2] - x.size()[2]
        diffX = x2.size()[3] - x.size()[3]
        if diffY != 0 or diffX != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x], dim=1)
        x = self.dec2(x)  # base*4 + base*4 -> base*2
        
        x = self.up(x)
        diffY = x1.size()[2] - x.size()[2]
        diffX = x1.size()[3] - x.size()[3]
        if diffY != 0 or diffX != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x1, x], dim=1)
        x = self.dec1(x)  # base*2 + base*2 -> base
        
        # Output
        out = torch.sigmoid(self.out_conv(x))
        return out

