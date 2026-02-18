"""Shared test fixtures for MNIST classifier tests."""

import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture
def sample_batch():
    """Create a fake batch of MNIST-like images (batch=8, channels=1, 28x28)."""
    return torch.randn(8, 1, 28, 28)


@pytest.fixture
def single_input():
    """Create a single MNIST-like input tensor (1, 1, 28, 28)."""
    return torch.randn(1, 1, 28, 28)


@pytest.fixture
def fake_grayscale_image():
    """Create a fake 28x28 grayscale PIL image."""
    pixels = np.random.randint(0, 255, (28, 28), dtype=np.uint8)
    return Image.fromarray(pixels, mode="L")


@pytest.fixture
def fake_rgb_image():
    """Create a fake 50x50 RGB PIL image."""
    pixels = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
    return Image.fromarray(pixels, mode="RGB")


@pytest.fixture
def fake_rgba_image():
    """Create a fake 50x50 RGBA PIL image."""
    pixels = np.random.randint(0, 255, (50, 50, 4), dtype=np.uint8)
    return Image.fromarray(pixels, mode="RGBA")


@pytest.fixture
def fake_large_grayscale_image():
    """Create a fake 100x150 grayscale PIL image (non-square, non-28x28)."""
    pixels = np.zeros((100, 150), dtype=np.uint8)
    return Image.fromarray(pixels, mode="L")


@pytest.fixture
def device():
    """Return the CPU device for testing (GPU not needed in tests)."""
    return torch.device("cpu")


@pytest.fixture(scope="session")
def mnist_data_dir(tmp_path_factory):
    """Session-scoped shared data dir — downloads MNIST once for all tests."""
    return str(tmp_path_factory.mktemp("mnist_data"))
