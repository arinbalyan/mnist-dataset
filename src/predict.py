"""Prediction module for MNIST CNN classifier.

Provides functions for:
- Making predictions from preprocessed tensors
- End-to-end prediction from PIL images
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.preprocessing import preprocess_custom_image


def predict(
    model: nn.Module, input_tensor: torch.Tensor, device: str = "cpu"
) -> tuple[int, list[float]]:
    """Run inference on a preprocessed input tensor.

    Args:
        model: Trained MNISTClassifier model.
        input_tensor: Preprocessed tensor of shape (1, 1, 28, 28).
        device: Device to run inference on.

    Returns:
        Tuple of (predicted_class_index, list_of_10_probabilities).
    """
    model.eval()
    model.to(device)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)

    probs_list = probabilities.squeeze().cpu().tolist()
    predicted_class = int(torch.argmax(probabilities, dim=1).item())

    return predicted_class, probs_list


def predict_from_image(
    model: nn.Module, image: Image.Image, device: str = "cpu"
) -> tuple[int, list[float]]:
    """Run inference on a PIL image.

    Handles any image format/size by preprocessing first.

    Args:
        model: Trained MNISTClassifier model.
        image: PIL Image of any size and mode.
        device: Device to run inference on.

    Returns:
        Tuple of (predicted_class_index, list_of_10_probabilities).
    """
    input_tensor = preprocess_custom_image(image)
    return predict(model, input_tensor, device)
