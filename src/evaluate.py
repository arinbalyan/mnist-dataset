"""Evaluation and visualization module for MNIST CNN classifier.

Provides functions for:
- Computing classification metrics (precision, recall, F1, accuracy)
- Generating confusion matrices
- Plotting training curves, confusion matrices, and sample predictions
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for file saving
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix as sk_confusion_matrix,
)
from pathlib import Path


def compute_classification_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    """Compute classification metrics for predictions.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary with per-class precision/recall/f1 and overall accuracy.
    """
    return classification_report(y_true, y_pred, output_dict=True, zero_division=0)


def compute_confusion_matrix(
    y_true: list[int], y_pred: list[int], num_classes: int = 10
) -> np.ndarray:
    """Compute confusion matrix.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        num_classes: Total number of classes.

    Returns:
        Confusion matrix of shape (num_classes, num_classes).
    """
    labels = list(range(num_classes))
    return sk_confusion_matrix(y_true, y_pred, labels=labels)


def plot_confusion_matrix(
    cm: np.ndarray, save_path: str, class_names: list[str] | None = None
) -> None:
    """Plot and save a confusion matrix heatmap.

    Args:
        cm: Confusion matrix array.
        save_path: File path to save the plot.
        class_names: Optional list of class names for axis labels.
    """
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: dict[str, list[float]], save_path: str) -> None:
    """Plot and save training/validation loss and accuracy curves.

    Args:
        history: Dict with keys 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
        save_path: File path to save the plot.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
    ax1.plot(epochs, history["val_loss"], "r-o", label="Val Loss", markersize=4)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy curves
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=4)
    ax2.plot(epochs, history["val_acc"], "r-o", label="Val Acc", markersize=4)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sample_predictions(
    images: list[np.ndarray],
    true_labels: list[int],
    pred_labels: list[int],
    save_path: str,
) -> None:
    """Plot and save a grid of sample predictions.

    Correct predictions shown in green, incorrect in red.

    Args:
        images: List of 2D numpy arrays (28x28 images).
        true_labels: Ground truth labels.
        pred_labels: Predicted labels.
        save_path: File path to save the plot.
    """
    num_samples = min(len(images), 9)
    rows = cols = 3

    fig, axes = plt.subplots(rows, cols, figsize=(8, 8))
    axes = axes.flatten()

    for i in range(num_samples):
        ax = axes[i]
        ax.imshow(images[i], cmap="gray")
        is_correct = true_labels[i] == pred_labels[i]
        color = "green" if is_correct else "red"
        ax.set_title(
            f"True: {true_labels[i]} | Pred: {pred_labels[i]}", color=color, fontsize=10
        )
        ax.axis("off")

    # Hide unused subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis("off")

    plt.suptitle("Sample Predictions", fontsize=14, fontweight="bold")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
