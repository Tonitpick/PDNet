import os
import logging
import torch
import torch.nn as nn
import shutil


class EMA:
    def __init__(self, models, decay):
        # models can be a list of modules
        self.models = models if isinstance(models, (list, tuple)) else [models]
        self.decay = decay
        self.shadow = {}
        self.backup = {}

    def register(self):
        for model in self.models:
            m = model.module if hasattr(model, 'module') else model
            for n, p in m.named_parameters():
                if p.requires_grad:
                    # Use id(model) to distinguish params with same name in different models
                    key = f"{id(model)}_{n}"
                    self.shadow[key] = p.data.clone()

    def update(self):
        for model in self.models:
            m = model.module if hasattr(model, 'module') else model
            for n, p in m.named_parameters():
                if p.requires_grad:
                    key = f"{id(model)}_{n}"
                    new_avg = (1.0 - self.decay) * p.data + self.decay * self.shadow[key]
                    self.shadow[key] = new_avg.clone()

    def apply_shadow(self):
        for model in self.models:
            m = model.module if hasattr(model, 'module') else model
            for n, p in m.named_parameters():
                if p.requires_grad:
                    key = f"{id(model)}_{n}"
                    self.backup[key] = p.data.clone()
                    p.data.copy_(self.shadow[key])

    def restore(self):
        for model in self.models:
            m = model.module if hasattr(model, 'module') else model
            for n, p in m.named_parameters():
                if p.requires_grad:
                    key = f"{id(model)}_{n}"
                    p.data.copy_(self.backup[key])
        self.backup = {}


def gradient_loss(pred, target, mask):
    # Calculate gradients
    dy_pred = pred[:, :, 1:] - pred[:, :, :-1]
    dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dy_gt = target[:, :, 1:] - target[:, :, :-1]
    dx_gt = target[:, :, :, 1:] - target[:, :, :, :-1]

    # Mask gradients
    mask_y = mask[:, :, 1:] * mask[:, :, :-1]
    mask_x = mask[:, :, :, 1:] * mask[:, :, :, :-1]

    loss_y = (torch.abs(dy_pred - dy_gt) * mask_y).sum() / (mask_y.sum() + 1e-6)
    loss_x = (torch.abs(dx_pred - dx_gt) * mask_x).sum() / (mask_x.sum() + 1e-6)
    return loss_y + loss_x


def get_logger(log_dir):
    logger = logging.getLogger('train')
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())
    logger.addHandler(logging.FileHandler(os.path.join(log_dir, 'log.txt')))
    return logger


def save_checkpoint(state, path):
    torch.save(state, path)