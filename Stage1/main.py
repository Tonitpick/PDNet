import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler

import dataset
import utils
import solver
from models import SwinIR, Stage2_Refine_Net, Stage2_Discriminator


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr_g", type=float, default=2e-4)
    parser.add_argument("--lr_d", type=float, default=2e-5)
    parser.add_argument("--lambda_adv", type=float, default=0.1)

    parser.add_argument("--data_folder", type=str, default="./data")
    parser.add_argument("--var_data", type=str, default="data.nc")
    parser.add_argument("--pre_data", type=str, default="pre.nc")
    parser.add_argument("--log_dir", type=str, default='./logs/gan_stage2')
    parser.add_argument("--resume", type=str, default="")

    # Dimensions
    parser.add_argument("--nt", default=3, type=int)
    parser.add_argument("--nx", default=16, type=int)
    parser.add_argument("--ny", default=32, type=int)
    parser.add_argument("--step_xy", default=3, type=int)
    parser.add_argument("--step_t", default=1, type=int)
    parser.add_argument("--log_interval", type=int, default=10)

    return parser.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.log_dir, exist_ok=True)
    logger = utils.get_logger(args.log_dir)

    # 1. Data
    train_set = dataset.GANRefineDataset(args, mode="train")
    val_set = dataset.GANRefineDataset(args, mode="valid")

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              sampler=RandomSampler(train_set, replacement=True, num_samples=5000),
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)

    # 2. Models
    # Input chans: 57 (based on dataset construction)
    swinir = SwinIR(in_chans=57, out_chans=1, img_size=(args.nx, args.ny)).to(device)
    refine = Stage2_Refine_Net(base_c=64).to(device)
    disc = Stage2_Discriminator(in_channels=1).to(device)

    # Load Weights
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        swinir.load_state_dict(ckpt['swinir'])
        refine.load_state_dict(ckpt['refine'])
        logger.info(f"Loaded weights from {args.resume}")

    # 3. Optimizers
    opt_G = optim.AdamW(list(swinir.parameters()) + list(refine.parameters()), lr=args.lr_g)
    opt_D = optim.AdamW(disc.parameters(), lr=args.lr_d)

    sched_G = optim.lr_scheduler.MultiStepLR(opt_G, [50, 100], 0.1)
    sched_D = optim.lr_scheduler.MultiStepLR(opt_D, [50, 100], 0.1)

    # Parallel
    if torch.cuda.device_count() > 1:
        swinir = nn.DataParallel(swinir)
        refine = nn.DataParallel(refine)
        disc = nn.DataParallel(disc)

    # EMA
    ema = utils.EMA([swinir, refine], decay=0.999)
    ema.register()

    best_loss = float('inf')

    # 4. Loop
    for epoch in range(1, args.epochs + 1):
        # Train
        metrics = solver.train_one_epoch(
            args, swinir, refine, disc, train_loader, epoch, device, logger,
            opt_G, opt_D, ema
        )

        sched_G.step()
        sched_D.step()

        # Log Epoch
        logger.info(
            f"End Ep {epoch} | Swin L1: {metrics['swin_l1']:.5f} | Ref L1: {metrics['refine_l1']:.5f} | Adv: {metrics['adv']:.5f}")

        # Eval
        if epoch > 10 and epoch % 1 == 0:
            ema.apply_shadow()
            val_loss = solver.evaluate(args, swinir, refine, val_loader, device)
            ema.restore()

            logger.info(f"Validation L1: {val_loss:.6f}")

            if val_loss < best_loss:
                best_loss = val_loss
                # Save unwrapped state dicts
                s_dict = swinir.module.state_dict() if hasattr(swinir, 'module') else swinir.state_dict()
                r_dict = refine.module.state_dict() if hasattr(refine, 'module') else refine.state_dict()
                utils.save_checkpoint({'swinir': s_dict, 'refine': r_dict},
                                      os.path.join(args.log_dir, "best_model.pth"))


if __name__ == "__main__":
    main()