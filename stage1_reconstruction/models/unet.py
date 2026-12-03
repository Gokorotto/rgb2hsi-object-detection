"""
Lightweight U-Net variant for RGB -> hyperspectral reconstruction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def double_conv(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """
    Standard U-Net encoder-decoder.
    """

    def __init__(self, in_ch=3, out_ch=31, base=64):
        super().__init__()
        # Encoder
        self.inc = double_conv(in_ch, base)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), double_conv(base, base * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), double_conv(base * 2, base * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), double_conv(base * 4, base * 8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), double_conv(base * 8, base * 8))
        
        # Decoder
        self.up1 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.conv1 = double_conv(base * 8 + base * 4, base * 4)  # x4 (base*8) + up (base*4) = base*12 -> base*4
        
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.conv2 = double_conv(base * 4 + base * 2, base * 2)  # x3 (base*4) + up (base*2) = base*6 -> base*2
        
        self.up3 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.conv3 = double_conv(base * 2 + base, base)  # x2 (base*2) + up (base) = base*3 -> base
        
        self.up4 = nn.ConvTranspose2d(base, base, 2, stride=2)
        self.conv4 = double_conv(base + base, base)  # x1 (base) + up (base) = base*2 -> base
        
        self.outc = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)  # base
        x2 = self.down1(x1)  # base*2
        x3 = self.down2(x2)  # base*4
        x4 = self.down3(x3)  # base*8
        x5 = self.down4(x4)  # base*8
        
        # Decoder
        x = self.up1(x5)  # base*4
        # Pad if needed
        diffY = x4.size()[2] - x.size()[2]
        diffX = x4.size()[3] - x.size()[3]
        if diffY != 0 or diffX != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x4, x], dim=1)  # base*8 + base*4 = base*12 -> wait, that's wrong
        x = self.conv1(x)  # base*4
        
        x = self.up2(x)  # base*2
        diffY = x3.size()[2] - x.size()[2]
        diffX = x3.size()[3] - x.size()[3]
        if diffY != 0 or diffX != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x3, x], dim=1)  # base*4 + base*2 = base*6
        x = self.conv2(x)  # base*2
        
        x = self.up3(x)  # base
        diffY = x2.size()[2] - x.size()[2]
        diffX = x2.size()[3] - x.size()[3]
        if diffY != 0 or diffX != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x], dim=1)  # base*2 + base = base*3
        x = self.conv3(x)  # base
        
        x = self.up4(x)  # base
        diffY = x1.size()[2] - x.size()[2]
        diffX = x1.size()[3] - x.size()[3]
        if diffY != 0 or diffX != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x1, x], dim=1)  # base + base = base*2
        x = self.conv4(x)  # base
        
        return torch.sigmoid(self.outc(x))
