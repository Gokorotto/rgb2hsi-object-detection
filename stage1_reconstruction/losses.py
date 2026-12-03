import torch
import torch.nn as nn


# pixel-wise sam in radians
def spectral_angle_loss(pred, target, eps=1e-8):
    p = pred.permute(0, 2, 3, 1).contiguous().view(-1, pred.shape[1])
    t = target.permute(0, 2, 3, 1).contiguous().view(-1, target.shape[1])
    cos = torch.sum(p * t, dim=1) / (torch.norm(p, dim=1) * torch.norm(t, dim=1) + eps)
    return torch.mean(torch.acos(torch.clamp(cos, -1 + 1e-7, 1 - 1e-7)))


# mrae loss
def mrae_loss(pred, target, eps=1e-8):
    return torch.mean(torch.abs(pred - target) / (target + eps))


# combined base + sam loss
class HSCLoss(nn.Module):
    def __init__(self, base_loss_type="l1", base_weight=1.0, sam_weight=0.1):
        super().__init__()
        self.base_weight = base_weight
        self.sam_weight = sam_weight
        kind = base_loss_type.lower()
        if kind == "l1":
            self.base_criterion = nn.L1Loss()
        elif kind == "mse":
            self.base_criterion = nn.MSELoss()
        elif kind == "mrae":
            self.base_criterion = mrae_loss
        else:
            raise ValueError(f"unknown loss: {kind}")

    def forward(self, pred, target):
        base_val = self.base_criterion(pred, target)
        sam_val = spectral_angle_loss(pred, target)
        total = self.base_weight * base_val + self.sam_weight * sam_val
        return total, base_val, sam_val
