import argparse
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler

import dataset
import utils
import solver
from model import Evo_Net


def get_args():
    parser = argparse.ArgumentParser(description="PDNet Training")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--data_folder", type=str, default="./data")
    parser.add_argument("--var_data", type=str, default="data.nc")
    parser.add_argument("--dem_path", type=str, default="./data/DEM")
    parser.add_argument("--log_dir", type=str, default='./logs')
    parser.add_argument("--save_name", type=str, default='evo_model')

    # Model Configs
    parser.add_argument("--nt", default=3, type=int)
    parser.add_argument("--nx", default=18, type=int)
    parser.add_argument("--ny", default=32, type=int)
    parser.add_argument("--pre_len", default=1, type=int)
    parser.add_argument("--step_xy", default=3, type=int)
    parser.add_argument("--step_t", default=1, type=int)
    parser.add_argument("--clip_grad", default=1.0, type=float)

    return parser.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.log_dir, exist_ok=True)
    logger = utils.get_logger(args.log_dir)

    # Data
    train_set = dataset.ERA5Dataset(args, mode="train")
    val_set = dataset.ERA5Dataset(args, mode="valid")

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              sampler=RandomSampler(train_set, replacement=True, num_samples=15000),
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    # Model & Opt
    model = Evo_Net(args).to(device)
    criterion = utils.UncertaintyLoss().to(device)

    optimizer = optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=args.lr, betas=(0.9, 0.999)
    )

    ema = utils.EMA(model, decay=0.999)
    ema.register()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    best_mae = float('inf')

    logger.info(f"Start Training: {args.epochs} epochs")

    for epoch in range(1, args.epochs + 1):
        # Train
        metrics = solver.train_epoch(args, model, train_loader, optimizer, criterion, ema, device)
        scheduler.step(metrics['rec'])

        # Log
        if epoch % 10 == 0:
            logger.info(f"Ep {epoch} | Loss: {metrics['loss']:.4f} | Rec: {metrics['rec']:.4f}")

        # Validate
        if epoch % 10 == 0:
            ema.apply_shadow()
            val_mae = solver.validate(model, val_loader, device)
            ema.restore()

            logger.info(f"Ep {epoch} Val MAE: {val_mae:.4f}")

            if val_mae < best_mae:
                best_mae = val_mae
                utils.save_checkpoint({
                    'epoch': epoch,
                    'state_dict': model.state_dict(),
                    'best_mae': best_mae
                }, True, args.log_dir, args.save_name)


if __name__ == "__main__":
    main()