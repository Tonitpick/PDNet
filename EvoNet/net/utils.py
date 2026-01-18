import torch
import torch.nn.functional as F


def make_grid(input):
    B, C, H, W = input.size()
    xx = torch.arange(0, W, device=input.device).view(1, -1).repeat(H, 1)
    yy = torch.arange(0, H, device=input.device).view(-1, 1).repeat(1, W)
    grid = torch.cat((xx.view(1, 1, H, W), yy.view(1, 1, H, W)), 1).float()
    return grid.repeat(B, 1, 1, 1)


def warp(input, flow, grid, mode="bilinear", padding_mode="zeros"):
    B, C, H, W = input.size()
    vgrid = grid + flow

    vgrid[:, 0] = 2.0 * vgrid[:, 0] / max(W - 1, 1) - 1.0
    vgrid[:, 1] = 2.0 * vgrid[:, 1] / max(H - 1, 1) - 1.0
    vgrid = vgrid.permute(0, 2, 3, 1)

    return F.grid_sample(input, vgrid, padding_mode=padding_mode, mode=mode, align_corners=True)


def dewarp(input, flow, grid, mode="bilinear", padding_mode="zeros"):
    return warp(input, -flow, grid, mode, padding_mode)