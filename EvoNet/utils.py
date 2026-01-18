import os
import logging
import torch
import torch.nn as nn
import shutil

class UncertaintyLoss(nn.Module):
    """Multi-task loss with automatic weighting (homoscedastic uncertainty)."""
    def __init__(self, num_channels=15, eps=1e-3):
        super().__init__()
        self.log_var = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, input, target):
        diff = (input - target).pow(2)
        loss_ch = torch.sqrt(diff + self.eps**2).mean(dim=(0, 2, 3))
        log_var = torch.clamp(self.log_var, min=-1.5)
        return (torch.exp(-log_var) * loss_ch + log_var).sum()

class EMA:
    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

    def register(self):
        m = self.model.module if hasattr(self.model, 'module') else self.model
        for n, p in m.named_parameters():
            if p.requires_grad: self.shadow[n] = p.data.clone()

    def update(self):
        m = self.model.module if hasattr(self.model, 'module') else self.model
        for n, p in m.named_parameters():
            if p.requires_grad:
                self.shadow[n] = (1.0 - self.decay) * p.data + self.decay * self.shadow[n]

    def apply_shadow(self):
        m = self.model.module if hasattr(self.model, 'module') else self.model
        for n, p in m.named_parameters():
            if p.requires_grad:
                self.backup[n] = p.data.clone()
                p.data.copy_(self.shadow[n])

    def restore(self):
        m = self.model.module if hasattr(self.model, 'module') else self.model
        for n, p in m.named_parameters():
            if p.requires_grad: p.data.copy_(self.backup[n])
        self.backup = {}

def get_logger(log_dir):
    logger = logging.getLogger('train')
    logger.setLevel(logging.DEBUG)
    logger.addHandler(logging.StreamHandler())
    logger.addHandler(logging.FileHandler(os.path.join(log_dir, 'log.txt')))
    return logger

def save_checkpoint(state, is_best, path, name):
    fname = os.path.join(path, f"{name}_latest.pth")
    torch.save(state, fname)
    if is_best:
        shutil.copyfile(fname, os.path.join(path, f"{name}_best.pth"))