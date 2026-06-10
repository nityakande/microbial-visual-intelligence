"""
Interpretability Visualizations — Grad-CAM & SHAP
Confirms biologically meaningful model attention on bacterial morphology.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import cv2
from pathlib import Path
from typing import Optional

# pytorch-grad-cam
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import shap


# ── Grad-CAM ──────────────────────────────────────────────────────────────────

class BacterialGradCAM:
    """
    Grad-CAM++ visualization for bacterial classification model.
    Highlights morphological regions driving the prediction.
    """

    def __init__(self, model, target_layer, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.device = device
        self.cam = GradCAMPlusPlus(
            model=model,
            target_layers=[target_layer],
        )

    def visualize(
        self,
        image_path: str,
        class_idx: Optional[int] = None,
        save_path: Optional[str] = None,
        class_names: Optional[list] = None,
    ) -> np.ndarray:
        """
        Generate and optionally save Grad-CAM++ overlay.

        Args:
            image_path : Path to input microscopy image
            class_idx  : Target class (None = predicted class)
            save_path  : Output file path
            class_names: List of class names for title

        Returns:
            cam_image (H, W, 3) overlay as numpy array
        """
        raw_img = np.array(Image.open(image_path).convert("RGB").resize((224, 224)))
        rgb_img = raw_img.astype(np.float32) / 255.0

        input_tensor = preprocess_image(
            rgb_img,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ).to(self.device)

        targets = [ClassifierOutputTarget(class_idx)] if class_idx is not None else None
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=targets)[0]

        cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

        if save_path is not None:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(raw_img); axes[0].set_title("Original Microscopy Image"); axes[0].axis("off")
            axes[1].imshow(grayscale_cam, cmap="jet"); axes[1].set_title("Grad-CAM++ Heatmap"); axes[1].axis("off")
            axes[2].imshow(cam_image); axes[2].set_title("Overlay (Biological Attention)"); axes[2].axis("off")

            if class_names and class_idx is not None:
                fig.suptitle(f"Class: {class_names[class_idx]}", fontsize=14, fontweight="bold")

            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Grad-CAM saved → {save_path}")

        return cam_image

    def batch_visualize(
        self,
        image_dir: str,
        class_names: list,
        num_samples: int = 9,
        save_path: str = "results/figures/gradcam_grid.png",
    ):
        """Generate a grid of Grad-CAM images across multiple classes."""
        image_paths = list(Path(image_dir).rglob("*.jpg"))[:num_samples]
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))

        for i, ax in enumerate(axes.flat):
            if i >= len(image_paths):
                ax.axis("off")
                continue
            cam_img = self.visualize(str(image_paths[i]))
            ax.imshow(cam_img)
            ax.set_title(image_paths[i].parent.name, fontsize=9)
            ax.axis("off")

        plt.suptitle("Grad-CAM++ Biological Attention Maps", fontsize=16, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Grad-CAM grid saved → {save_path}")


# ── SHAP ──────────────────────────────────────────────────────────────────────

class BacterialSHAP:
    """
    SHAP DeepExplainer for pixel-level attribution on bacterial images.
    Confirms model attends to cell morphology, not background artifacts.
    """

    def __init__(self, model, background_loader, device: str = "cpu", n_background: int = 100):
        self.model = model.to(device).eval()
        self.device = device

        # Build background distribution from training data
        bg_images = []
        for images, _ in background_loader:
            bg_images.append(images)
            if sum(x.shape[0] for x in bg_images) >= n_background:
                break
        background = torch.cat(bg_images)[:n_background].to(device)

        self.explainer = shap.DeepExplainer(model, background)

    def explain(
        self,
        test_images: torch.Tensor,
        class_names: list,
        save_path: str = "results/figures/shap_explanations.png",
        max_display: int = 5,
    ):
        """
        Compute and visualize SHAP values for test images.

        Args:
            test_images: (N, 3, H, W) tensor
            class_names: List of class names
            save_path   : Output file path
            max_display : Number of images to display
        """
        test_images = test_images[:max_display].to(self.device)
        shap_values = self.explainer.shap_values(test_images)

        # Convert for visualization: (N, 3, H, W) → (N, H, W, 3)
        shap_numpy = [
            np.transpose(sv, (0, 2, 3, 1)) for sv in shap_values
        ]
        test_numpy = np.transpose(
            test_images.cpu().numpy(), (0, 2, 3, 1)
        )

        # Unnormalize for display
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        test_numpy = (test_numpy * std + mean).clip(0, 1)

        shap.image_plot(
            shap_numpy,
            -test_numpy,
            class_names[:len(shap_values)],
            show=False,
        )
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"SHAP explanations saved → {save_path}")


# ── Confusion Matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true, y_pred, class_names: list,
    save_path: str = "results/figures/confusion_matrix.png",
    normalize: bool = True,
):
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        cm, annot=True, fmt=".2f" if normalize else "d",
        cmap="Blues", xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, ax=ax, annot_kws={"size": 7},
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Normalized Confusion Matrix — Bacterial Species", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved → {save_path}")
