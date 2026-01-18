import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


# ==========================================
# 1. Basic Convolution Blocks (from module.py)
# ==========================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel=3, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            spectral_norm(nn.Conv2d(in_channels, mid_channels, kernel, padding=kernel // 2)),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            spectral_norm(nn.Conv2d(mid_channels, out_channels, kernel, padding=kernel // 2)),
        )
        self.shortcut = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            spectral_norm(nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2))
        )

    def forward(self, x):
        return self.double_conv(x) + self.shortcut(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, kernel=3):
        super().__init__()
        self.op = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, kernel)
        )

    def forward(self, x): return self.op(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True, kernel=3):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) if bilinear else nn.ConvTranspose2d(
            in_channels, in_channels // 2, 2, 2)
        # Calculates input channels after concatenation
        self.conv = DoubleConv(in_channels, out_channels, kernel=kernel, mid_channels=in_channels // 2)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


# ==========================================
# 2. Noise Projector (from noise_projector.py)
# ==========================================
class ProjBlock(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(ProjBlock, self).__init__()
        self.one_conv = spectral_norm(nn.Conv2d(in_channel, out_channel, kernel_size=1, padding=0))
        self.double_conv = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=1)),
            nn.ReLU(),
            spectral_norm(nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1))
        )

    def forward(self, x):
        return self.one_conv(x) + self.double_conv(x)


class Noise_Projector(nn.Module):
    def __init__(self, input_length=32, output_channels=64):
        super(Noise_Projector, self).__init__()
        self.conv_first = spectral_norm(nn.Conv2d(input_length, input_length * 2, kernel_size=3, padding=1))
        self.L1 = ProjBlock(input_length * 2, output_channels)
        self.L2 = ProjBlock(output_channels, output_channels)
        self.scale = nn.Parameter(torch.tensor(0.1), requires_grad=True)

    def forward(self, x):
        x = self.conv_first(x)
        x = self.L1(x)
        x = self.L2(x)
        return x * self.scale