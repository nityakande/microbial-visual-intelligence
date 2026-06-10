"""
Evaluation script — Microbial Visual Intelligence System
Run: python evaluate.py --config configs/config.yaml --checkpoint results/checkpoints/best_model.pth
"""

import argparse
import yaml
import json
import numpy as np
import torch
from pathlib import Path
from torch.cuda.amp import autocast
from sklearn.metrics import classification_report

from src.dataset.dibas_dataset import build_dataloaders, DIBaSDataset
from src.models.microbial_net import MicrobialVisionNet
from src.utils.metrics import compute_metrics, print_classification_report
from src.utils.checkpoint import load_checkpoint
from src.visualization.interpretability import (
    BacterialGradCAM, plot_confusion_matrix
)


@torch.no_grad()
def evaluate(cfg: dict, checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders = build_dataloaders(
        root_dir=cfg["paths"]["data_dir"] + "raw/DIBaS",
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=4,
    )
    test_ds = DIBaSDataset(
        cfg["paths"]["data_dir"] + "raw/DIBaS", split="test",
        image_size=cfg["data"]["image_size"],
    )
    class_names = test_ds.class_names

    model = MicrobialVisionNet(
        num_classes=cfg["data"]["num_classes"],
        backbone=cfg["model"]["backbone"],
        pretrained=False,
    ).to(device)
    load_checkpoint(model, checkpoint_path, device=device)
    model.eval()

    all_preds, all_labels, all_probs = [], [], []

    for images, labels in loaders["test"]:
        images = images.to(device)
        with autocast():
            logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
        all_probs.append(probs)

    all_probs = np.vstack(all_probs)
    metrics = compute_metrics(all_labels, all_preds, all_probs)

    print("\n" + "=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")
    print_classification_report(all_labels, all_preds, class_names)

    # Save metrics
    with open(cfg["paths"]["metrics_dir"] + "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Confusion matrix
    plot_confusion_matrix(
        all_labels, all_preds, class_names,
        save_path=cfg["paths"]["figures_dir"] + "confusion_matrix.png",
    )

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default="results/checkpoints/best_model.pth")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    evaluate(cfg, args.checkpoint)
