"""Checkpoint save/load utilities."""

import torch
from pathlib import Path


def save_checkpoint(model, optimizer, epoch: int, metrics: dict, path):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }, path)


def load_checkpoint(model, path, optimizer=None, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} | Metrics: {ckpt['metrics']}")
    return ckpt["epoch"], ckpt["metrics"]
