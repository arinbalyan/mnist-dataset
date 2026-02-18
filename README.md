# MNIST Handwritten Digit Classifier

## Overview

AI-based image classification application that classifies handwritten digits (0-9) using a Convolutional Neural Network trained on the MNIST dataset. Features a Streamlit web interface for real-time predictions from uploaded images.

## Project Structure

```
hawkAeroSystem/
├── app/
│   └── streamlit_app.py        # Streamlit web application
├── docs/
│   └── approach.md             # Detailed approach documentation
├── models/
│   └── mnist_cnn.pth           # Trained model weights (after training)
├── notebooks/
│   └── train_mnist_cnn.py      # Self-contained training script (Colab-ready)
├── outputs/                    # Generated plots and visualizations
├── src/
│   ├── __init__.py
│   ├── model.py                # CNN architecture (MNISTClassifier)
│   ├── preprocessing.py        # Image transforms and data loading
│   ├── train.py                # Training pipeline with CLI
│   ├── predict.py              # Inference functions
│   └── evaluate.py             # Metrics and visualization
├── tests/
│   ├── conftest.py
│   ├── test_model.py
│   ├── test_preprocessing.py
│   ├── test_train.py
│   ├── test_predict.py
│   └── test_evaluate.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager

### Installation

```bash
git clone <repository-url>
cd hawkAeroSystem
uv sync
```

### Training the Model

#### Option 1: Local Training (GPU/CPU)

```bash
uv run python -m src.train --epochs 10 --batch-size 64
```

Full CLI options:

```bash
uv run python -m src.train \
    --epochs 10 \
    --batch-size 64 \
    --lr 0.001 \
    --data-dir ./data \
    --output-dir models/
```

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs` | 10 | Number of training epochs |
| `--batch-size` | 64 | Training batch size |
| `--lr` | 0.001 | Adam optimizer learning rate |
| `--data-dir` | `./data` | MNIST dataset directory |
| `--output-dir` | `models/` | Output directory for model and plots |

Training generates:
- `models/mnist_cnn.pth` — trained model weights
- `models/plots/training_curves.png` — loss and accuracy curves
- `models/plots/confusion_matrix.png` — confusion matrix heatmap
- `models/plots/sample_predictions.png` — sample prediction grid

#### Option 2: Google Colab

1. Upload `notebooks/train_mnist_cnn.py` to Google Colab (or convert to `.ipynb`)
2. Uncomment the `!pip install` line in the first cell
3. Run all cells — the notebook is fully self-contained
4. Download the saved `mnist_cnn.pth` file
5. Place it at `models/mnist_cnn.pth` in the project

### Running the Streamlit App

```bash
uv run streamlit run app/streamlit_app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser. Upload a photo of a handwritten digit to get predictions with confidence scores.

### Running Tests

```bash
uv run pytest tests/ -v
```

## Approach

The model uses a lightweight CNN architecture (~200K parameters) with two convolutional layers for feature extraction and two fully connected layers for classification. Key design decisions:

- **Architecture**: Conv1(1→32, 3x3) → ReLU → MaxPool → Conv2(32→64, 3x3) → ReLU → MaxPool → Dropout(0.25) → FC1(1600→128) → ReLU → Dropout(0.5) → FC2(128→10). Returns raw logits.
- **Preprocessing**: Images are normalized using MNIST statistics (mean=0.1307, std=0.3081). Custom images are converted to grayscale, resized to 28x28, and run through the same pipeline.
- **Training**: Adam optimizer with CrossEntropyLoss. Default 10 epochs at lr=0.001 with batch size 64.
- **Evaluation**: Test accuracy, per-class precision/recall/F1, confusion matrix analysis, and sample prediction visualization.

For a detailed writeup, see [docs/approach.md](docs/approach.md).

## Results

- Model achieves **>98% accuracy** on the MNIST test set
- **~200K parameters** — trains in under 5 minutes on GPU, ~15 minutes on CPU
- Most confused digit pairs: (3,5), (4,9), (7,2) — understandable due to visual similarity
- All 10 digit classes achieve >96% per-class F1-score

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | PyTorch, torchvision |
| Web App | Streamlit |
| Visualization | Matplotlib, Seaborn |
| Metrics | scikit-learn |
| Image Processing | Pillow, NumPy |
| Package Manager | uv |
| Testing | pytest |

## Hardware Requirements

| | Specification |
|---|---|
| **Minimum** | Any CPU with 4GB RAM |
| **Recommended** | NVIDIA GPU with 2GB+ VRAM |
| **Tested on** | GTX 1650Ti (4GB VRAM), i9-10th gen, 16GB DDR4 |
