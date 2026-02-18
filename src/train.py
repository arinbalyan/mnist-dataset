"""Training pipeline for MNIST CNN classifier.

Provides functions for:
- Training a model for one epoch
- Evaluating model accuracy and loss
- Saving and loading model checkpoints
"""

import torch
import torch.nn as nn
from pathlib import Path

from src.model import MNISTClassifier


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str = "cpu",
) -> float:
    """Train the model for one epoch.

    Args:
        model: The neural network model.
        dataloader: Iterable of (images, labels) batches.
        optimizer: The optimizer for updating weights.
        criterion: The loss function.
        device: Device to train on ('cpu' or 'cuda').

    Returns:
        Average loss across all batches in the epoch.
    """
    model.train()
    model.to(device)
    total_loss = 0.0
    num_batches = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def evaluate_model(
    model: nn.Module, dataloader, device: str = "cpu"
) -> tuple[float, float]:
    """Evaluate model accuracy and loss on a dataset.

    Args:
        model: The neural network model.
        dataloader: Iterable of (images, labels) batches.
        device: Device to evaluate on ('cpu' or 'cuda').

    Returns:
        Tuple of (accuracy_percentage, average_loss).
    """
    model.eval()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    num_batches = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            num_batches += 1

    accuracy = 100.0 * correct / total if total > 0 else 0.0
    avg_loss = total_loss / max(num_batches, 1)

    return accuracy, avg_loss


def save_model(model: nn.Module, path: str) -> None:
    """Save model weights to a file.

    Args:
        model: The neural network model.
        path: File path to save the model weights.
    """
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)


def load_model(path: str, device: str = "cpu") -> MNISTClassifier:
    """Load model weights from a file.

    Args:
        path: File path to load the model weights from.
        device: Device to load the model onto.

    Returns:
        MNISTClassifier model with loaded weights.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    save_path = Path(path)
    if not save_path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    model = MNISTClassifier()
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model


def _collect_predictions(
    model: nn.Module, dataloader, device: str = "cpu"
) -> tuple[list[int], list[int], list]:
    """Collect all true labels, predicted labels, and sample images from a dataloader.

    Used after training to generate evaluation visualizations.

    Args:
        model: Trained model in eval mode.
        dataloader: Test dataloader.
        device: Device to run inference on.

    Returns:
        Tuple of (true_labels, pred_labels, sample_images) where
        sample_images is a list of 2D numpy arrays (first 9 images).
    """
    import numpy as np

    model.eval()
    all_true: list[int] = []
    all_pred: list[int] = []
    sample_images: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_true.extend(labels.cpu().tolist())
            all_pred.extend(predicted.cpu().tolist())

            # Collect first 9 images for sample predictions grid
            if len(sample_images) < 9:
                for img in images.cpu():
                    if len(sample_images) < 9:
                        # Denormalize: image = tensor * std + mean
                        img_np = img.squeeze().numpy() * 0.3081 + 0.1307
                        sample_images.append(img_np)

    return all_true, all_pred, sample_images


def main() -> None:
    """CLI entry point for training the MNIST CNN classifier.

    Parses command-line arguments, trains the model, generates evaluation
    visualizations, and saves the trained model.
    """
    import argparse
    import time

    from src.preprocessing import load_mnist_data
    from src.evaluate import (
        compute_classification_metrics,
        compute_confusion_matrix,
        plot_confusion_matrix,
        plot_training_curves,
        plot_sample_predictions,
    )

    # --- Argument parsing ---
    parser = argparse.ArgumentParser(
        description="Train MNIST CNN classifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Batch size for training"
    )
    parser.add_argument(
        "--lr", type=float, default=0.001, help="Learning rate for Adam optimizer"
    )
    parser.add_argument(
        "--data-dir", type=str, default="./data", help="Directory for MNIST data"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/",
        help="Directory to save model and outputs",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # --- Device detection ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("MNIST CNN Training Pipeline")
    print("=" * 60)
    print(f"Device:      {device.upper()}", end="")
    if device == "cuda":
        print(f" ({torch.cuda.get_device_name(0)})")
    else:
        print()
    print(f"Epochs:      {args.epochs}")
    print(f"Batch size:  {args.batch_size}")
    print(f"LR:          {args.lr}")
    print(f"Data dir:    {args.data_dir}")
    print(f"Output dir:  {args.output_dir}")
    print("=" * 60)

    # --- Data loading ---
    print("\nLoading MNIST dataset...")
    train_loader, test_loader = load_mnist_data(
        batch_size=args.batch_size, data_dir=args.data_dir
    )
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Test batches:  {len(test_loader)}")

    # --- Model, optimizer, criterion ---
    model = MNISTClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {total_params:,}")

    # --- Training loop ---
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    print("\nStarting training...\n")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)

        # Evaluate on train and test sets
        train_acc, _ = evaluate_model(model, train_loader, device)
        val_acc, val_loss = evaluate_model(model, test_loader, device)

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        epoch_time = time.time() - epoch_start
        print(
            f"Epoch [{epoch:2d}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}% | "
            f"Time: {epoch_time:.1f}s"
        )

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.1f}s")

    # --- Post-training evaluation ---
    print("\nGenerating evaluation visualizations...")

    # Collect predictions on test set
    all_true, all_pred, sample_images = _collect_predictions(model, test_loader, device)

    # Classification metrics
    metrics = compute_classification_metrics(all_true, all_pred)
    print(f"\nClassification Report:")
    print(f"  Overall Accuracy: {metrics['accuracy'] * 100:.2f}%")
    for digit in range(10):
        d = metrics[str(digit)]
        print(
            f"  Digit {digit}: "
            f"Precision={d['precision']:.3f}  "
            f"Recall={d['recall']:.3f}  "
            f"F1={d['f1-score']:.3f}"
        )

    # Confusion matrix
    cm = compute_confusion_matrix(all_true, all_pred)
    plot_confusion_matrix(cm, str(plots_dir / "confusion_matrix.png"))
    print(f"  Saved: {plots_dir / 'confusion_matrix.png'}")

    # Training curves
    plot_training_curves(history, str(plots_dir / "training_curves.png"))
    print(f"  Saved: {plots_dir / 'training_curves.png'}")

    # Sample predictions
    sample_true = all_true[:9]
    sample_pred = all_pred[:9]
    plot_sample_predictions(
        sample_images,
        sample_true,
        sample_pred,
        str(plots_dir / "sample_predictions.png"),
    )
    print(f"  Saved: {plots_dir / 'sample_predictions.png'}")

    # --- Save model ---
    model_path = output_dir / "mnist_cnn.pth"
    save_model(model, str(model_path))
    print(f"\nModel saved to: {model_path}")

    # --- Summary ---
    final_acc = history["val_acc"][-1]
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"  Device:          {device.upper()}")
    print(f"  Total params:    {total_params:,}")
    print(f"  Epochs:          {args.epochs}")
    print(f"  Final Val Acc:   {final_acc:.2f}%")
    print(f"  Final Val Loss:  {history['val_loss'][-1]:.4f}")
    print(f"  Training time:   {total_time:.1f}s")
    print(f"  Model saved to:  {model_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
