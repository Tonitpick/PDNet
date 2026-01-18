import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


# ================= Components (Merged from module.py) =================
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c, kernel=3, mid_c=None):
        super().__init__()
        if not mid_c: mid_c = out_c
        self.double_conv = nn.Sequential(
            nn.BatchNorm2d(in_c), nn.ReLU(True),
            spectral_norm(nn.Conv2d(in_c, mid_c, kernel, padding=kernel // 2)),
            nn.BatchNorm2d(mid_c), nn.ReLU(True),
            spectral_norm(nn.Conv2d(mid_c, out_c, kernel, padding=kernel // 2))
        )
        self.shortcut = nn.Sequential(
            nn.BatchNorm2d(in_c),
            spectral_norm(nn.Conv2d(in_c, out_c, kernel, padding=kernel // 2))
        )

    def forward(self, x):
        return self.double_conv(x) + self.shortcut(x)


class Down(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.op = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_c, out_c))

    def forward(self, x): return self.op(x)


class Up(nn.Module):
    def __init__(self, in_c, out_c, bilinear=True):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) if bilinear else nn.ConvTranspose2d(
            in_c, in_c // 2, 2, 2)
        self.conv = DoubleConv(in_c, out_c, mid_c=in_c // 2)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY, diffX = x2.size()[2] - x1.size()[2], x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 1)

    def forward(self, x): return self.conv(x)


# ================= Evolution Network =================
class Evolution_Network(nn.Module):
    def __init__(self, n_channels, n_classes, base_c=64, bilinear=True, motion_channels=4):
        super(Evolution_Network, self).__init__()
        factor = 2 if bilinear else 1

        # Encoder
        self.inc = DoubleConv(n_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        self.down4 = Down(base_c * 8, base_c * 16 // factor)

        # Decoder 1: Intensity/Reconstruction
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.outc = OutConv(base_c, n_classes)
        self.gamma = nn.Parameter(torch.zeros(1, n_classes, 1, 1), requires_grad=True)

        # Decoder 2: Motion/Flow
        self.up1_v = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2_v = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3_v = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4_v = Up(base_c * 2, base_c, bilinear)
        self.outc_v = OutConv(base_c, motion_channels)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Branch 1
        out = self.up1(x5, x4)
        out = self.up2(out, x3)
        out = self.up3(out, x2)
        out = self.up4(out, x1)
        intensity = self.outc(out) * self.gamma

        # Branch 2
        v = self.up1_v(x5, x4)
        v = self.up2_v(v, x3)
        v = self.up3_v(v, x2)
        v = self.up4_v(v, x1)
        motion = self.outc_v(v)

        return intensity, motion