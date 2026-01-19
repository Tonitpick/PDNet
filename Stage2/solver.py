import torch
import torch.nn.functional as F


def train_epoch(args, model, loader, optimizer, criterion, ema, device):
    model.train()
    metrics = {'loss': 0, 'rec': 0, 'smooth': 0, 'sparse': 0}

    # Sobel filters for smoothness
    sobel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32).view(1, 1, 3, 3).to(device)
    sobel_y = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32).view(1, 1, 3, 3).to(device)

    for data in loader:
        inp, tgt, dem, mask, time_map = [x.float().to(device) for x in data]
        tgt = tgt.squeeze(2)

        optimizer.zero_grad()
        pred, flow, intensity = model(inp, dem, mask, time_map)

        # 1. Reconstruction Loss
        loss_rec = criterion(pred, tgt)

        # 2. Smoothness Loss
        B, T, C, H, W = flow.shape
        flow_flat = flow.view(B * T * C, 1, H, W)
        dx = F.conv2d(flow_flat, sobel_x, padding=1)
        dy = F.conv2d(flow_flat, sobel_y, padding=1)
        loss_smooth = torch.mean(torch.abs(dx) + torch.abs(dy))

        # 3. Sparsity Loss
        loss_sparse = torch.mean(torch.abs(intensity))

        loss = loss_rec + 0.01 * loss_smooth + 0.1 * loss_sparse
        loss.backward()

        if args.clip_grad > 0:
            torch.nn.utils.clip_grad_value_(model.parameters(), args.clip_grad)

        optimizer.step()
        if ema: ema.update()

        metrics['loss'] += loss.item()
        metrics['rec'] += loss_rec.item()
        metrics['smooth'] += loss_smooth.item()
        metrics['sparse'] += loss_sparse.item()

    return {k: v / len(loader) for k, v in metrics.items()}


def validate(model, loader, device):
    model.eval()
    total_mae = 0.0
    with torch.no_grad():
        for data in loader:
            inp, tgt, dem, mask, time_map = [x.float().to(device) for x in data]
            pred, _, _ = model(inp, dem, mask, time_map)
            total_mae += F.l1_loss(pred, tgt.squeeze(2)).item()
    return total_mae / len(loader)