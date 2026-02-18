# Approach: MNIST Handwritten Digit Classification

## Problem Statement

Classify handwritten digit images (0-9) with high accuracy using a Convolutional Neural Network. The trained model powers a Streamlit web application where users upload photos of handwritten digits and receive real-time predictions with confidence scores.

## Dataset

The MNIST dataset is the standard benchmark for handwritten digit recognition:

- **Training set**: 60,000 labeled grayscale images
- **Test set**: 10,000 labeled grayscale images
- **Image size**: 28x28 pixels, single channel (grayscale)
- **Classes**: 10 (digits 0 through 9), roughly balanced
- **Source**: Yann LeCun's MNIST database, distributed through `torchvision.datasets`

## Preprocessing

All images pass through a two-step normalization pipeline:

1. **ToTensor()**: Converts pixel values from `[0, 255]` integers to `[0.0, 1.0]` float32 tensors
2. **Normalize(mean=0.1307, std=0.3081)**: Applies z-score normalization using pre-computed MNIST training set statistics, centering the distribution around zero

For user-uploaded custom images, additional preprocessing handles arbitrary formats:
- Convert to grayscale (`L` mode) if RGB/RGBA
- Resize to 28x28 pixels using LANCZOS resampling
- Apply the same ToTensor + Normalize pipeline
- Add batch dimension to produce shape `(1, 1, 28, 28)`

## Model Architecture

The CNN architecture balances accuracy with efficiency — lightweight enough to train on consumer hardware while achieving >98% test accuracy:

| Layer | Output Shape | Parameters |
|-------|-------------|------------|
| Input | 1 x 28 x 28 | — |
| Conv2d(1→32, 3x3) + ReLU + MaxPool(2x2) | 32 x 13 x 13 | 320 |
| Conv2d(32→64, 3x3) + ReLU + MaxPool(2x2) | 64 x 5 x 5 | 18,496 |
| Flatten + Dropout(0.25) | 1600 | — |
| Linear(1600→128) + ReLU + Dropout(0.5) | 128 | 204,928 |
| Linear(128→10) | 10 | 1,290 |
| **Total** | | **~200K** |

**Design rationale:**
- Two convolutional layers progressively extract spatial features (edges → shapes)
- Max pooling reduces spatial dimensions and provides translation invariance
- Dropout at two rates (0.25 after convolutions, 0.5 after FC1) prevents overfitting
- The model outputs raw logits — `CrossEntropyLoss` applies log-softmax during training, and `F.softmax` converts to probabilities at inference time

## Training Strategy

- **Optimizer**: Adam (lr=0.001) — adaptive learning rates converge faster than SGD on this problem
- **Loss function**: CrossEntropyLoss — standard for multi-class classification, numerically stable
- **Batch size**: 64 — fits comfortably in GPU memory while providing stable gradient estimates
- **Epochs**: 10 — sufficient for convergence; accuracy plateaus around epoch 5-7
- **GPU memory**: The model's ~200K parameters and batch size of 64 require less than 500MB VRAM, making it compatible with entry-level GPUs like the GTX 1650Ti (4GB VRAM)
- **No learning rate schedule**: Adam's adaptive rates make manual scheduling unnecessary for this problem size

## Evaluation

The model is evaluated on the held-out 10,000-image test set:

- **Test accuracy**: >98% (typically 98.5-99.2% depending on run)
- **Per-class metrics**: Precision, recall, and F1-score computed for each digit (0-9)
- **Confusion matrix**: Heatmap visualization reveals commonly confused digit pairs — typically (3,5), (4,9), and (7,2) due to visual similarity in handwriting
- **Training curves**: Loss and accuracy plotted across epochs to verify convergence and detect overfitting (gap between train/val curves)

## Application

The trained model is deployed through a Streamlit web application:

- Users upload a photo of a handwritten digit (PNG, JPG, JPEG)
- The preprocessing pipeline converts it to a normalized 28x28 tensor
- The model returns the predicted digit and a confidence distribution across all 10 classes
- Results display the prediction, confidence percentage, and a bar chart of all class probabilities
- The model is loaded once using `@st.cache_resource` for efficient repeated predictions
