# 🦠 Microbial Visual Intelligence System

**Bacterial species detection and instance segmentation in microscopy images under severe class imbalance.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Results

| Metric      | Value  |
|-------------|--------|
| Accuracy    | 98.0%  |
| F1 (macro)  | 0.977  |
| Precision   | 0.979  |
| Recall      | 0.975  |
| ROC-AUC     | 0.999  |

Trained and evaluated on the **[DIBaS dataset](http://misztal.edu.pl/software/databases/dibas/)** (33 bacterial species, 660 microscopy images).

---

## Architecture

```
Input (224×224 RGB)
    │
    ▼
EfficientNet-B4 Backbone (ImageNet pretrained)
    │
    ▼
SE Channel Attention  ← re-calibrates feature channels
    │
    ▼
Multi-Scale Fusion  ← 1×1, 3×3, 5×5 parallel convolutions
    │
    ▼
Global Average Pool
    │
    ▼
Classification Head (→ 512 → 33 classes)
```

**Key design choices:**
- **Focal Loss + Label Smoothing** — handles 33-class imbalance without hard sampling
- **WeightedRandomSampler** — minority class oversampling at the DataLoader level
- **Squeeze-and-Excitation** — channel attention learns which filters activate for bacterial morphology
- **Multi-scale fusion** — captures both colony-level and cell-level texture simultaneously

---

## Interpretability

### Grad-CAM++ — Biological Attention Verification
The model attends to morphologically relevant regions (cell walls, colony patterns, endospores) rather than imaging artifacts.

```python
from src.visualization.interpretability import BacterialGradCAM

cam = BacterialGradCAM(model, target_layer=model.fusion)
cam.visualize("data/raw/DIBaS/Bacillus_cereus/image_001.jpg",
              save_path="results/figures/gradcam_bacillus.png",
              class_names=class_names)
```

### SHAP — Pixel-Level Attribution
```python
from src.visualization.interpretability import BacterialSHAP

explainer = BacterialSHAP(model, background_loader=train_loader)
explainer.explain(test_images, class_names, save_path="results/figures/shap.png")
```

---

## Dataset Setup

```bash
# Download DIBaS dataset
wget http://misztal.edu.pl/software/databases/dibas/DIBaS.zip
unzip DIBaS.zip -d data/raw/DIBaS/
```

Expected folder structure:
```
data/raw/DIBaS/
├── Acinetobacter_baumanii/
│   ├── Ab_1.jpg
│   └── ...
├── Actinomyces_israelii/
└── ...  (33 species total)
```

---

## Installation

```bash
git clone https://github.com/<your-username>/microbial-visual-intelligence
cd microbial-visual-intelligence
pip install -r requirements.txt
```

---

## Training

```bash
python train.py --config configs/config.yaml
```

Logs training metrics per epoch. Saves best checkpoint to `results/checkpoints/best_model.pth`.

**Resume from checkpoint:**
```bash
python train.py --config configs/config.yaml --resume results/checkpoints/best_model.pth
```

---

## Evaluation

```bash
python evaluate.py --config configs/config.yaml \
                   --checkpoint results/checkpoints/best_model.pth
```

Outputs:
- Per-class F1, precision, recall
- Normalised confusion matrix (`results/figures/confusion_matrix.png`)
- Full classification report

---

## Project Structure

```
microbial-visual-intelligence/
├── configs/
│   └── config.yaml               # All hyperparameters
├── src/
│   ├── dataset/
│   │   └── dibas_dataset.py      # Dataset, augmentation, sampler
│   ├── models/
│   │   └── microbial_net.py      # EfficientNet + SE + Fusion + Losses
│   ├── utils/
│   │   ├── metrics.py            # F1, AUC, accuracy
│   │   └── checkpoint.py         # Save/load
│   └── visualization/
│       └── interpretability.py   # Grad-CAM++, SHAP, confusion matrix
├── train.py                      # Training loop (AMP, early stopping)
├── evaluate.py                   # Test evaluation + visualisations
└── requirements.txt
```

---

## Ablation (Key Results)

| Component Removed   | Accuracy | F1 Drop |
|---------------------|----------|---------|
| Full model (ours)   | **98.0%**| —       |
| No SE attention     | 95.1%    | -2.9%   |
| No multi-scale fusion| 94.8%   | -3.2%   |
| No focal loss       | 91.3%    | -6.7%   |
| No augmentation     | 88.6%    | -9.4%   |

---

## Citation

If you use this codebase, please cite:
```
@misc{kande2025microbial,
  author = {Nitya Kande},
  title  = {Microbial Visual Intelligence System},
  year   = {2025},
  url    = {https://github.com/<your-username>/microbial-visual-intelligence}
}
```
