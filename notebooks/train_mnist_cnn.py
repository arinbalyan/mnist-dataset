# %% [markdown]
# # MNIST Handwritten Digit Classification with PyTorch CNN
#
# This notebook trains a Convolutional Neural Network (CNN) to classify
# handwritten digits (0-9) from the MNIST dataset. The model achieves >98%
# accuracy with a lightweight architecture (~200K parameters).
#
# **Sections:**
# 1. Setup & Imports
# 2. Configuration / Hyperparameters
# 3. Model Definition
# 4. Data Loading
# 5. Training Loop
# 6. Training Curves
# 7. Evaluation (Test Accuracy & Classification Report)
# 8. Confusion Matrix
# 9. Sample Predictions Grid
# 10. Save Model
# 11. Summary

# %% — Setup & Imports
# Uncomment the line below when running on Google Colab:
# !pip install torch torchvision matplotlib seaborn scikit-learn

import time

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

print(f"PyTorch version: {torch.__version__}")

# %% — Configuration / Hyperparameters
# All tunable parameters in one place for easy experimentation.

BATCH_SIZE = 64
LR = 0.001
EPOCHS = 10
DATA_DIR = "./data"
MODEL_SAVE_PATH = "mnist_cnn.pth"

# MNIST normalization constants (pre-computed from training set)
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

# Device detection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")


# %% — Model Definition
# CNN architecture designed for MNIST: lightweight yet effective.
# Duplicated inline so this notebook is fully self-contained (no src/ imports).


class MNISTClassifier(nn.Module):
    """
    Simple CNN for classifying 28x28 grayscale digit images into 10 classes.

    Architecture:
        Input (1x28x28)
        -> Conv1 (32 filters, 3x3) -> ReLU -> MaxPool(2x2)    => 32x13x13
        -> Conv2 (64 filters, 3x3) -> ReLU -> MaxPool(2x2)    => 64x5x5
        -> Flatten + Dropout(0.25)                              => 1600
        -> FC1 (128 neurons) -> ReLU -> Dropout(0.5)           => 128
        -> FC2 (10 neurons, raw logits)                        => 10

    Returns raw logits — use CrossEntropyLoss for training,
    F.softmax(output, dim=1) for inference probabilities.
    """

    def __init__(self) -> None:
        super().__init__()
        # Convolutional feature extractor
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=0)
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=3, padding=0
        )

        # Pooling and regularization
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(p=0.25)
        self.dropout2 = nn.Dropout(p=0.5)

        # Fully connected classifier
        # After conv1(28->26)->pool(26->13)->conv2(13->11)->pool(11->5): 64*5*5 = 1600
        self.fc1 = nn.Linear(in_features=64 * 5 * 5, out_features=128)
        self.fc2 = nn.Linear(in_features=128, out_features=10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))  # Conv block 1
        x = self.pool(F.relu(self.conv2(x)))  # Conv block 2
        x = self.dropout1(x.flatten(start_dim=1))
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


# Print model summary
model = MNISTClassifier().to(device)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model: MNISTClassifier")
print(f"  Total parameters:     {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
print(f"\n{model}")

# %% — Data Loading
# Download MNIST and create train/test DataLoaders with normalization.

transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ]
)

train_dataset = datasets.MNIST(
    root=DATA_DIR, train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root=DATA_DIR, train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Training samples:   {len(train_dataset):,}")
print(f"Test samples:       {len(test_dataset):,}")
print(f"Train batches:      {len(train_loader)}")
print(f"Test batches:       {len(test_loader)}")
print(f"Image shape:        {train_dataset[0][0].shape}")
print(f"Number of classes:  {len(train_dataset.classes)}")

# %% — Training Loop
# Train the CNN with Adam optimizer and CrossEntropyLoss.
# Track train/val loss and accuracy each epoch.

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

# History for plotting
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

print(f"\nStarting training for {EPOCHS} epochs on {device}...\n")
start_time = time.time()

for epoch in range(1, EPOCHS + 1):
    epoch_start = time.time()

    # --- Training phase ---
    model.train()
    running_loss = 0.0
    num_batches = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    train_loss = running_loss / num_batches

    # --- Evaluation phase (train set accuracy) ---
    model.eval()
    train_correct = 0
    train_total = 0
    with torch.no_grad():
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
    train_acc = 100.0 * train_correct / train_total

    # --- Evaluation phase (test set) ---
    val_correct = 0
    val_total = 0
    val_running_loss = 0.0
    val_batches = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_running_loss += loss.item()
            val_batches += 1
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    val_loss = val_running_loss / val_batches
    val_acc = 100.0 * val_correct / val_total

    # Record history
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    epoch_time = time.time() - epoch_start
    print(
        f"Epoch [{epoch:2d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.2f}% | "
        f"Time: {epoch_time:.1f}s"
    )

total_time = time.time() - start_time
print(f"\nTraining complete in {total_time:.1f}s")

# %% — Training Curves
# Visualize how loss and accuracy changed across epochs.

epochs_range = range(1, EPOCHS + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss curves
ax1.plot(epochs_range, history["train_loss"], "b-o", label="Train Loss", markersize=5)
ax1.plot(epochs_range, history["val_loss"], "r-o", label="Val Loss", markersize=5)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("Training & Validation Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Accuracy curves
ax2.plot(epochs_range, history["train_acc"], "b-o", label="Train Acc", markersize=5)
ax2.plot(epochs_range, history["val_acc"], "r-o", label="Val Acc", markersize=5)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.set_title("Training & Validation Accuracy")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle("Training Curves", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("training_curves.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: training_curves.png")

# %% — Evaluation (Test Accuracy & Classification Report)
# Compute per-digit precision, recall, and F1-score on the test set.

model.eval()
all_true = []
all_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        all_true.extend(labels.cpu().tolist())
        all_pred.extend(predicted.cpu().tolist())

test_acc = 100.0 * sum(t == p for t, p in zip(all_true, all_pred)) / len(all_true)
print(f"Test Accuracy: {test_acc:.2f}%\n")

# Classification report
target_names = [f"Digit {i}" for i in range(10)]
report = classification_report(
    all_true, all_pred, target_names=target_names, zero_division=0
)
print("Classification Report:")
print(report)

# %% — Confusion Matrix
# Heatmap showing which digits are most commonly confused.

cm = confusion_matrix(all_true, all_pred, labels=list(range(10)))

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[str(i) for i in range(10)],
    yticklabels=[str(i) for i in range(10)],
    ax=ax,
)
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label", fontsize=12)
ax.set_title("Confusion Matrix — MNIST Test Set", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: confusion_matrix.png")

# %% — Sample Predictions Grid
# Display a 3x3 grid of test images with predictions.
# Green title = correct, Red title = incorrect.

# Get a batch of test images
sample_images, sample_labels = next(iter(test_loader))
sample_images_device = sample_images.to(device)

model.eval()
with torch.no_grad():
    sample_outputs = model(sample_images_device)
    _, sample_preds = torch.max(sample_outputs, 1)

sample_preds = sample_preds.cpu().tolist()
sample_labels = sample_labels.tolist()

fig, axes = plt.subplots(3, 3, figsize=(8, 8))
axes = axes.flatten()

for i in range(9):
    ax = axes[i]
    # Denormalize for display: image = tensor * std + mean
    img = sample_images[i].squeeze().numpy() * MNIST_STD[0] + MNIST_MEAN[0]
    ax.imshow(img, cmap="gray")

    true_label = sample_labels[i]
    pred_label = sample_preds[i]
    is_correct = true_label == pred_label
    color = "green" if is_correct else "red"
    symbol = "\u2713" if is_correct else "\u2717"

    ax.set_title(
        f"True: {true_label} | Pred: {pred_label} {symbol}", color=color, fontsize=10
    )
    ax.axis("off")

plt.suptitle(
    "Sample Predictions (Green=Correct, Red=Wrong)", fontsize=14, fontweight="bold"
)
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: sample_predictions.png")

# %% — Save Model
# Save trained weights to disk. Load later with:
#   model = MNISTClassifier()
#   model.load_state_dict(torch.load('mnist_cnn.pth', map_location='cpu'))

torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"Model saved to: {MODEL_SAVE_PATH}")

# Verify the saved model loads correctly
verify_model = MNISTClassifier()
verify_model.load_state_dict(
    torch.load(MODEL_SAVE_PATH, map_location="cpu", weights_only=True)
)
verify_model.eval()
print("Model verification: OK (loaded and eval mode set)")

# %% — Summary
# Final training summary with key metrics and configuration.

print("=" * 60)
print("TRAINING SUMMARY")
print("=" * 60)
print(f"  Device:            {device}")
if device.type == "cuda":
    print(f"  GPU:               {torch.cuda.get_device_name(0)}")
print(f"  Model:             MNISTClassifier (CNN)")
print(f"  Total params:      {total_params:,}")
print(f"  Trainable params:  {trainable_params:,}")
print(f"  Epochs:            {EPOCHS}")
print(f"  Batch size:        {BATCH_SIZE}")
print(f"  Learning rate:     {LR}")
print(f"  Optimizer:         Adam")
print(f"  Loss function:     CrossEntropyLoss")
print(f"  Final Train Loss:  {history['train_loss'][-1]:.4f}")
print(f"  Final Val Loss:    {history['val_loss'][-1]:.4f}")
print(f"  Final Train Acc:   {history['train_acc'][-1]:.2f}%")
print(f"  Final Val Acc:     {history['val_acc'][-1]:.2f}%")
print(f"  Training time:     {total_time:.1f}s")
print(f"  Model saved to:    {MODEL_SAVE_PATH}")
print("=" * 60)
print("\nDone! Upload mnist_cnn.pth to your project at models/mnist_cnn.pth")
