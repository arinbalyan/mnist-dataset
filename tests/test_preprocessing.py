"""Tests for image preprocessing pipeline.

Covers MNIST transform, custom image preprocessing, and dataset loading.
"""

import numpy as np
import pytest
import torch
from PIL import Image


class TestGetMnistTransform:
    """Tests for the standard MNIST normalization transform."""

    def test_transform_produces_correct_shape(self):
        """Transform should output (1, 28, 28) tensor from 28x28 PIL image."""
        from src.preprocessing import get_mnist_transform

        transform = get_mnist_transform()
        fake_image = Image.fromarray(
            np.random.randint(0, 255, (28, 28), dtype=np.uint8), mode="L"
        )
        tensor = transform(fake_image)
        assert tensor.shape == (1, 28, 28)

    def test_transform_produces_float32(self):
        """Output tensor should be float32 for model compatibility."""
        from src.preprocessing import get_mnist_transform

        transform = get_mnist_transform()
        fake_image = Image.fromarray(
            np.random.randint(0, 255, (28, 28), dtype=np.uint8), mode="L"
        )
        tensor = transform(fake_image)
        assert tensor.dtype == torch.float32

    def test_transform_values_are_normalized(self):
        """Values should not be raw 0-255 after normalization."""
        from src.preprocessing import get_mnist_transform

        transform = get_mnist_transform()
        # Create image with known pixel values (all 128)
        image_data = np.full((28, 28), 128, dtype=np.uint8)
        fake_image = Image.fromarray(image_data, mode="L")
        tensor = transform(fake_image)
        # After ToTensor (128/255 ≈ 0.502) and Normalize (mean=0.1307, std=0.3081)
        # result ≈ (0.502 - 0.1307) / 0.3081 ≈ 1.206
        # Should NOT be raw 0-255 range
        assert tensor.max().item() < 10.0
        assert tensor.min().item() > -10.0


class TestPreprocessCustomImage:
    """Tests for preprocessing user-uploaded images for inference."""

    def test_grayscale_image_produces_correct_shape(self):
        """28x28 grayscale image should produce (1, 1, 28, 28) tensor."""
        from src.preprocessing import preprocess_custom_image

        image = Image.fromarray(
            np.random.randint(0, 255, (28, 28), dtype=np.uint8), mode="L"
        )
        tensor = preprocess_custom_image(image)
        assert tensor.shape == (1, 1, 28, 28)

    def test_large_image_is_resized(self):
        """Arbitrary sized image should be resized to 1x1x28x28."""
        from src.preprocessing import preprocess_custom_image

        large_image = Image.fromarray(np.zeros((100, 150), dtype=np.uint8), mode="L")
        tensor = preprocess_custom_image(large_image)
        assert tensor.shape == (1, 1, 28, 28)

    def test_rgb_image_is_converted(self):
        """RGB image should be converted to grayscale before processing."""
        from src.preprocessing import preprocess_custom_image

        rgb_image = Image.fromarray(np.zeros((50, 50, 3), dtype=np.uint8), mode="RGB")
        tensor = preprocess_custom_image(rgb_image)
        assert tensor.shape == (1, 1, 28, 28)

    def test_rgba_image_is_converted(self):
        """RGBA image should be converted to grayscale before processing."""
        from src.preprocessing import preprocess_custom_image

        rgba_image = Image.fromarray(np.zeros((50, 50, 4), dtype=np.uint8), mode="RGBA")
        tensor = preprocess_custom_image(rgba_image)
        assert tensor.shape == (1, 1, 28, 28)

    def test_output_is_float32(self):
        """Preprocessed tensor should be float32."""
        from src.preprocessing import preprocess_custom_image

        image = Image.fromarray(
            np.random.randint(0, 255, (28, 28), dtype=np.uint8), mode="L"
        )
        tensor = preprocess_custom_image(image)
        assert tensor.dtype == torch.float32

    def test_small_image_is_upscaled(self):
        """Tiny image (e.g. 5x5) should be upscaled to 28x28."""
        from src.preprocessing import preprocess_custom_image

        tiny_image = Image.fromarray(np.zeros((5, 5), dtype=np.uint8), mode="L")
        tensor = preprocess_custom_image(tiny_image)
        assert tensor.shape == (1, 1, 28, 28)


class TestLoadMnistData:
    """Tests for MNIST dataset loading via DataLoader.

    Uses session-scoped mnist_data_dir fixture so MNIST is downloaded once.
    """

    def test_returns_two_dataloaders(self, mnist_data_dir):
        """Should return train and test DataLoader objects."""
        from src.preprocessing import load_mnist_data
        from torch.utils.data import DataLoader

        train_loader, test_loader = load_mnist_data(
            batch_size=32, data_dir=mnist_data_dir
        )
        assert isinstance(train_loader, DataLoader)
        assert isinstance(test_loader, DataLoader)

    def test_batch_shape_is_correct(self, mnist_data_dir):
        """First batch should have shape (batch_size, 1, 28, 28)."""
        from src.preprocessing import load_mnist_data

        train_loader, _ = load_mnist_data(batch_size=16, data_dir=mnist_data_dir)
        images, labels = next(iter(train_loader))
        assert images.shape == (16, 1, 28, 28)
        assert labels.shape == (16,)

    def test_labels_are_in_valid_range(self, mnist_data_dir):
        """Labels should be integers in [0, 9]."""
        from src.preprocessing import load_mnist_data

        train_loader, _ = load_mnist_data(batch_size=32, data_dir=mnist_data_dir)
        _, labels = next(iter(train_loader))
        assert labels.min().item() >= 0
        assert labels.max().item() <= 9
