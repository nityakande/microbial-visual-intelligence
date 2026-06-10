"""
Training script — Microbial Visual Intelligence System
Run: python train.py --config configs/config.yaml
"""

import os
import argparse
import yaml
import json
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, classification_report,
)
import wandb

from src.dataset.dibas_dataset import build_dataloaders, DIBaSDataset
from src.models.microbial_net import MicrobialVisionNet, CombinedLoss
from src.utils.metrics import compute_metrics
from src.utils.checkpoint import save_checkpoint, load_checkpoint


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Training epoch ────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with autocast():
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = total_loss / len(loader)
    return metrics


# ── Validation epoch ──────────────────────────────────────────────────────────

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, all_preds, all_labels, all_probs = 0.0, [], [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with autocast():
            logits = model(images)
            loss = criterion(logits, labels)

        total_loss += loss.item()
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        all_probs.append(probs)

    all_probs = np.vstack(all_probs)
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics["loss"] = total_loss / len(loader)
    return metrics


# ── Main training loop ────────────────────────────────────────────────────────

def train(cfg: dict):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # W&B logging (optional)
    use_wandb = cfg.get("wandb", {}).get("enabled", False)
    if use_wandb:
        wandb.init(project="microbial-visual-intelligence", config=cfg)

    # Data
    loaders = build_dataloaders(
        root_dir=cfg["paths"]["data_dir"] + "raw/DIBaS",
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=4,
    )
    train_ds = DIBaSDataset(
        cfg["paths"]["data_dir"] + "raw/DIBaS",
        split="train",
        image_size=cfg["data"]["image_size"],
    )
    class_weights = train_ds.get_class_weights().to(device)
    num_classes = cfg["data"]["num_classes"]

    # Model
    model = MicrobialVisionNet(
        num_classes=num_classes,
        backbone=cfg["model"]["backbone"],
        pretrained=cfg["model"]["pretrained"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    print(MicrobialVisionNet.count_parameters(model))

    # Loss
    criterion = CombinedLoss(
        num_classes=num_classes,
        alpha=cfg["training"]["focal_loss_alpha"],
        gamma=cfg["training"]["focal_loss_gamma"],
        class_weights=class_weights,
    )

    # Optimizer & scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["epochs"], eta_min=1e-6
    )
    scaler = GradScaler()

    best_f1 = 0.0
    patience_counter = 0
    history = {"train": [], "val": []}

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(model, loaders["train"], optimizer, criterion, scaler, device)
        val_metrics = validate(model, loaders["val"], criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch:02d}/{cfg['training']['epochs']}] "
            f"| Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} F1: {train_metrics['f1']:.4f} "
            f"| Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} F1: {val_metrics['f1']:.4f} "
            f"| {elapsed:.1f}s"
        )

        if use_wandb:
            wandb.log({"epoch": epoch, **{f"train/{k}": v for k, v in train_metrics.items()},
                       **{f"val/{k}": v for k, v in val_metrics.items()}})

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, val_metrics, ckpt_dir / "best_model.pth")
            print(f"  ✓ New best F1: {best_f1:.4f} — checkpoint saved")
        else:
            patience_counter += 1
            if patience_counter >= cfg["training"]["early_stopping_patience"]:
                print(f"Early stopping at epoch {epoch}")
                break

    # Save history
    with open(cfg["paths"]["metrics_dir"] + "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best Val F1: {best_f1:.4f}")
    return history


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    Path(cfg["paths"]["metrics_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["figures_dir"]).mkdir(parents=True, exist_ok=True)

    train(cfg)
