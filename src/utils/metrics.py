"""Evaluation metrics for multi-class bacterial classification."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix,
    classification_report,
)
from typing import Optional


def compute_metrics(
    y_true: list,
    y_pred: list,
    y_proba: Optional[np.ndarray] = None,
) -> dict:
    """
    Compute classification metrics.

    Args:
        y_true  : Ground-truth labels
        y_pred  : Predicted labels
        y_proba : Softmax probabilities (N, C) — required for ROC-AUC

    Returns:
        dict of metric_name -> value
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    metrics = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "f1":        f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall":    recall_score(y_true, y_pred, average="macro", zero_division=0),
    }

    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="macro"
            )
        except ValueError:
            metrics["roc_auc"] = float("nan")

    return metrics


def print_classification_report(y_true, y_pred, class_names: list):
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
