"""
PyTorch-Native Vision Mamba (HSIMamba)
Simulates the Selective State Space (S6) mechanism using pure PyTorch.
Avoids the need for custom CUDA kernel compilation on Windows.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimplifiedSSM(nn.Module):
    """
    A pure PyTorch approximation of the Selective State Space Model.
    Uses Cumulative Sums and data-dependent gating to simulate the selective memory.
    """
    def __init__(self, d_model, dt_rank=16):
        super().__init__()
        self.d_model = d_model
        
        # Data-dependent projections for B, C, and Delta (step size)
        self.proj_b = nn.Linear(d_model, d_model)
        self.proj_c = nn.Linear(d_model, d_model)
        self.proj_dt = nn.Sequential(
            nn.Linear(d_model, dt_rank),
            nn.Linear(dt_rank, d_model)
        )
        
    def forward(self, x):
        # x: (B, L, D)
        B, L, D = x.shape
        
        dt = F.softplus(self.proj_dt(x)) # (B, L, D)
        B_val = self.proj_b(x) # (B, L, D)
        C_val = self.proj_c(x) # (B, L, D)
        
        # Pure PyTorch fast cumulative sum approximation of the SSM integral
        # This acts as a directional selective scan
        input_scaled = B_val * x * dt
        
        # We simulate the state 'h' by taking a cumulative sum along the sequence.
        h = torch.cumsum(input_scaled, dim=1) 
        
        # Output projection
        y = h * C_val
        return y

class PyTorchMambaBlock(nn.Module):
    def __init__(self, dim, expand=2):
        super().__init__()
        inner_dim = int(dim * expand)
        
        self.in_proj = nn.Linear(dim, inner_dim * 2)
        self.conv1d = nn.Conv1d(inner_dim, inner_dim, kernel_size=3, padding=1, groups=inner_dim)
        
        self.ssm = SimplifiedSSM(inner_dim)
        
        self.out_proj = nn.Linear(inner_dim, dim)
        self.act = nn.SiLU()
        
    def forward(self, x):
        # x: (B, L, D)
        x_proj = self.in_proj(x)
        x_ssm, x_res = x_proj.chunk(2, dim=-1)
        
        # Local 1D conv (simulates Mamba's local feature extraction)
        x_ssm = x_ssm.transpose(1, 2)
        x_ssm = self.act(self.conv1d(x_ssm))
        x_ssm = x_ssm.transpose(1, 2)
        
        # SSM Core
        x_ssm = self.ssm(x_ssm)
        
        # Gating and Output
        out = x_ssm * self.act(x_res)
        out = self.out_proj(out)
        return out

class VisualMambaBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mamba = PyTorchMambaBlock(dim)
        
    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        
        # Flatten to sequence
        shortcut = x
        x = x.view(B, C, -1).transpose(1, 2) # (B, H*W, C)
        
        x = self.norm(x)
        x = self.mamba(x)
        
        # Reshape back to image
        x = x.transpose(1, 2).view(B, C, H, W)
        return shortcut + x

class HSIMamba(nn.Module):
    """
    Visual Mamba Architecture for RGB-to-HSI.
    """
    def __init__(self, in_ch=3, out_ch=31, dim=64, num_blocks=4):
        super().__init__()
        self.embed = nn.Conv2d(in_ch, dim, 3, padding=1)
        self.blocks = nn.Sequential(*[VisualMambaBlock(dim) for _ in range(num_blocks)])
        self.out_conv = nn.Conv2d(dim, out_ch, 3, padding=1)
        
    def forward(self, x):
        x = self.embed(x)
        x = self.blocks(x)
        x = self.out_conv(x)
        return torch.sigmoid(x)
