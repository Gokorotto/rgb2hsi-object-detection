"""
Loss fonksiyonları: L1 + Spectral Angle Loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

def spectral_angle_loss(pred, target, eps=1e-8):
    """
    Spectral Angle Mapper (SAM) loss
    Her piksel için spektral açıyı hesaplar
    """
    pred_flat = pred.permute(0, 2, 3, 1).contiguous().view(-1, pred.shape[1])
    target_flat = target.permute(0, 2, 3, 1).contiguous().view(-1, target.shape[1])
    
    pred_norm = torch.norm(pred_flat, dim=1, keepdim=True)
    target_norm = torch.norm(target_flat, dim=1, keepdim=True)
    
    dot = torch.sum(pred_flat * target_flat, dim=1)
    cos = dot / (pred_norm.squeeze() * target_norm.squeeze() + eps)
    cos = torch.clamp(cos, -1 + 1e-7, 1 - 1e-7)
    
    angle = torch.acos(cos)
    return torch.mean(angle)

def mrae_loss(pred, target, eps=1e-8):
    """
    Mean Relative Absolute Error (MRAE) loss
    Tez ve makalelerin standart sıralama metriği.
    """
    return torch.mean(torch.abs(pred - target) / (target + eps))

class HSCLoss(nn.Module):
    """
    Esnek tasarlanmış kombine loss fonksiyonu:
    Ablasyon (ablation) deneyleri için L1, MSE veya MRAE ana loss olarak seçilebilir.
    Her zaman spektral şekli korumak için opsiyonel SAM eklenebilir.
    """
    def __init__(self, base_loss_type='l1', base_weight=1.0, sam_weight=0.1):
        super().__init__()
        self.base_loss_type = base_loss_type.lower()
        self.base_weight = base_weight
        self.sam_weight = sam_weight
        
        if self.base_loss_type == 'l1':
            self.base_criterion = nn.L1Loss()
        elif self.base_loss_type == 'mse':
            self.base_criterion = nn.MSELoss()
        elif self.base_loss_type == 'mrae':
            self.base_criterion = mrae_loss
        else:
            raise ValueError(f"Bilinmeyen ana loss türü: {self.base_loss_type}")
    
    def forward(self, pred, target):
        base_val = self.base_criterion(pred, target)
        sam_val = spectral_angle_loss(pred, target)
        
        total = self.base_weight * base_val + self.sam_weight * sam_val
        return total, base_val, sam_val











