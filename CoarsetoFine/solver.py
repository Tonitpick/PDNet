import torch
import torch.nn.functional as F


def gradient_loss(pred, target, mask):
    # Simple gradient loss
    dy = torch.abs(pred[:, :, 1:] - target[:, :, 1:]) * mask[:, :, 1:]
    dx = torch.abs(pred[:, :, :, 1:] - target[:, :, :, 1:]) * mask[:, :, :, 1:]
    return (dy.sum() + dx.sum()) / (mask.sum() + 1e-6)


def train_epoch(args, swinir, refine, disc, loader, opt_G, opt_D, device, logger, epoch):
    swinir.train()
    refine.train()
    disc.train()

    avg_l1 = 0

    for i, data in enumerate(loader):
        # Adjust indices based on dataset.py concatenation logic
        # input: [45(clim) + 1(dem) + 2(time)] = 48
        inp, h_dem, target, mask = [x.to(device) for x in data]

        clim_low = inp[:, :45]
        time_low = inp[:, 46:48]
        time_high = F.interpolate(time_low, size=h_dem.shape[2:], mode='bilinear')

        # 1. Generator Step
        y_base = swinir(inp)  # Placeholder usage

        # Refine
        y_final, _ = refine(y_base.detach(), h_dem, time_high, clim_low)

        # Loss
        l1 = (torch.abs(y_final - target) * mask).sum() / (mask.sum() + 1e-6)
        grad = gradient_loss(y_final, target, mask)

        d_fake = disc(y_final * mask)
        d_real = disc(target * mask).detach()
        adv = F.mse_loss(d_fake, torch.ones_like(d_fake))

        loss_G = l1 + 0.03 * grad + 0.01 * adv

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        # 2. Discriminator Step
        if i % 5 == 0:
            d_real_loss = F.mse_loss(disc(target * mask), torch.ones_like(d_fake))
            d_fake_loss = F.mse_loss(disc(y_final.detach() * mask), torch.zeros_like(d_fake))
            loss_D = (d_real_loss + d_fake_loss) * 0.5

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

        avg_l1 += l1.item()

    return avg_l1 / len(loader)