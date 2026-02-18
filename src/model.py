"""
CNN model architecture for MNIST digit classification.

Defines a simple but effective Convolutional Neural Network that achieves >99%
accuracy on the MNIST handwritten digit dataset. Architecture is intentionally
lightweight (~200K parameters) to train quickly on consumer GPUs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTClassifier(nn.Module):
    """
    Simple CNN for classifying 28x28 grayscale digit images into 10 classes (0-9).

    Architecture:
        Input (1x28x28)
        -> Conv1 (32 filters, 3x3) -> ReLU -> MaxPool(2x2)    => 32x13x13
        -> Conv2 (64 filters, 3x3) -> ReLU -> MaxPool(2x2)    => 64x5x5
        -> Flatten + Dropout(0.25)                              => 1600
        -> FC1 (128 neurons) -> ReLU -> Dropout(0.5)           => 128
        -> FC2 (10 neurons, raw logits)                        => 10

    Note:
        Forward pass returns raw logits (no softmax).
        Use nn.CrossEntropyLoss for training (applies log-softmax internally).
        Use F.softmax(output, dim=1) when you need probabilities for inference.
    """

    def __init__(self) -> None:
        super().__init__()

        # Convolutional feature extractor
        self.conv1 = nn.Conv2d(
            in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=0
        )
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=0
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
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, 1, 28, 28).

        Returns:
            Raw logits of shape (batch_size, 10).
        """
        # Conv block 1: conv -> relu -> pool
        x = self.pool(F.relu(self.conv1(x)))

        # Conv block 2: conv -> relu -> pool
        x = self.pool(F.relu(self.conv2(x)))

        # Flatten spatial dimensions and apply dropout
        x = self.dropout1(x.flatten(start_dim=1))

        # Fully connected block
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)

        return x
