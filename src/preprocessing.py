"""Image preprocessing pipeline for MNIST classification.

Handles MNIST dataset loading, standard normalization transforms,
and custom image preprocessing for user-uploaded images.
"""

from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# MNIST dataset statistics (pre-computed from training set)
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

# Standard MNIST image dimensions
MNIST_IMAGE_SIZE = 28


def get_mnist_transform() -> transforms.Compose:
    """Return the standard MNIST normalization transform.

    Converts a PIL grayscale image to a normalized float32 tensor.
    ToTensor() scales pixel values from [0, 255] to [0.0, 1.0],
    then Normalize() applies z-score normalization using MNIST statistics.

    Returns:
        transforms.Compose: Pipeline of ToTensor + Normalize.
    """
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )


def preprocess_custom_image(image: Image.Image):
    """Preprocess a user-uploaded image for MNIST model inference.

    Converts any image (RGB, RGBA, grayscale, any size) into a
    normalized (1, 1, 28, 28) tensor ready for the CNN.

    Steps:
        1. Convert to grayscale ('L' mode)
        2. Resize to 28x28 using LANCZOS resampling
        3. Apply MNIST normalization transform
        4. Add batch dimension via unsqueeze(0)

    Args:
        image: A PIL Image in any mode (L, RGB, RGBA, etc.)

    Returns:
        torch.Tensor: Shape (1, 1, 28, 28), dtype float32.
    """
    # Convert to grayscale if not already
    if image.mode != "L":
        image = image.convert("L")

    # Resize to MNIST dimensions
    image = image.resize((MNIST_IMAGE_SIZE, MNIST_IMAGE_SIZE), Image.LANCZOS)

    # Apply normalization and add batch dimension
    transform = get_mnist_transform()
    tensor = transform(image)
    return tensor.unsqueeze(0)


def load_mnist_data(
    batch_size: int = 64,
    data_dir: str = "./data",
) -> tuple[DataLoader, DataLoader]:
    """Load the MNIST dataset and return train/test DataLoaders.

    Downloads the dataset automatically if not present in data_dir.
    Applies standard MNIST normalization.

    Args:
        batch_size: Number of samples per batch.
        data_dir: Directory to store/load the MNIST dataset.

    Returns:
        Tuple of (train_loader, test_loader) DataLoader instances.
    """
    transform = get_mnist_transform()

    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, test_loader
