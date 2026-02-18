"""Streamlit web application for MNIST digit classification.

Upload a handwritten digit image and get real-time predictions
from the trained CNN model with confidence scores.
"""

import streamlit as st
from pathlib import Path
import sys

# Add project root to path so src.* imports resolve when running from /app
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# --- Page Configuration (MUST be first st.* call) ---
st.set_page_config(
    page_title="MNIST Digit Classifier",
    page_icon="🔢",
    layout="centered",
)

# --- Constants ---
MODEL_PATH = project_root / "models" / "mnist_cnn.pth"
# Force CPU: ~200K param model runs sub-millisecond on CPU.
# Avoids 3-5s CUDA context initialization overhead on cold start.
DEVICE = "cpu"
CLASS_NAMES = [str(i) for i in range(10)]


# --- Session State Initialization ---
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0


# --- Cached Model Loader ---
@st.cache_resource
def load_trained_model():
    """Load the trained MNIST model (cached across sessions).

    Uses CPU-only inference to avoid CUDA initialization overhead.
    For a ~200K parameter model, CPU inference is sub-millisecond.

    Returns:
        Loaded model or None if model file not found.
    """
    if not MODEL_PATH.exists():
        return None
    try:
        # Lazy import: defer torch/model imports until actually needed
        from src.train import load_model

        model = load_model(str(MODEL_PATH), device=DEVICE)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


# --- Helper Functions ---
def display_confidence_chart(confidences: list[float]):
    """Display a bar chart of prediction confidence for all digits."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "Digit": CLASS_NAMES,
            "Confidence": [c * 100 for c in confidences],
        }
    )
    df = df.set_index("Digit")
    st.bar_chart(df, y="Confidence", color="#4CAF50")


def get_confidence_color(confidence: float) -> str:
    """Return a color based on confidence level."""
    if confidence > 0.8:
        return "green"
    elif confidence > 0.5:
        return "orange"
    else:
        return "red"


def reset_uploader():
    """Increment the file uploader key to clear the uploaded file."""
    st.session_state["uploader_key"] += 1


# --- Sidebar ---
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    **MNIST Digit Classifier**

    A Convolutional Neural Network trained on the
    MNIST dataset to recognize handwritten digits (0-9).
    """)

    st.divider()

    st.subheader("🏗️ Model Architecture")
    st.markdown("""
    - **Conv1**: 32 filters, 3×3 kernel
    - **Conv2**: 64 filters, 3×3 kernel
    - **FC1**: 128 neurons
    - **FC2**: 10 outputs (digits 0-9)
    - **~200K** total parameters
    """)

    st.divider()

    st.subheader(f"💻 Device: `{DEVICE.upper()}`")
    st.info("CPU inference (optimized for fast cold-start)")

    st.divider()

    st.subheader("📝 How to Use")
    st.markdown("""
    1. Draw a digit (0-9) on white paper
    2. Take a photo or scan it
    3. Upload the image above
    4. See the prediction!

    **Tips for best results:**
    - Use dark ink on white paper
    - Center the digit in the frame
    - Crop close to the digit
    """)


# --- Main Content ---
st.title("🔢 MNIST Handwritten Digit Classifier")
st.markdown(
    "Upload an image of a handwritten digit (0-9) and the CNN model "
    "will predict which digit it is with confidence scores."
)

# Early model-file check (instant — no torch import needed)
if not MODEL_PATH.exists():
    st.error("⚠️ **Model not found!**")
    st.markdown(f"""
    No trained model found at `{MODEL_PATH}`.

    **To train the model, run one of:**

    ```bash
    # Option 1: Local training
    uv run python -m src.train --epochs 10 --output-dir models/

    # Option 2: Use the Colab notebook
    # Upload notebooks/train_mnist_cnn.ipynb to Google Colab
    # Run all cells and download the model
    # Place it at models/mnist_cnn.pth
    ```
    """)
    st.stop()

# --- File Upload (key changes on reset to clear the widget) ---
st.divider()
uploaded_file = st.file_uploader(
    "Upload a digit image",
    type=["png", "jpg", "jpeg"],
    help="Upload a photo of a handwritten digit (0-9)",
    key=f"file_uploader_{st.session_state['uploader_key']}",
)

if uploaded_file is not None:
    try:
        # Lazy imports: only load heavy modules when an image is actually uploaded.
        # Defers torch (~5-10s cold import) until the user actually needs it.
        from PIL import Image
        from src.predict import predict_from_image
        from src.preprocessing import preprocess_custom_image

        # Load model on first prediction (cached for subsequent runs)
        with st.spinner("Loading model (first prediction only)..."):
            model = load_trained_model()

        if model is None:
            st.error("❌ Failed to load model. Check console for errors.")
            st.stop()

        # Load the uploaded image
        image = Image.open(uploaded_file)

        # Create preprocessed version for display
        preprocessed_tensor = preprocess_custom_image(image)
        # Squeeze to (28, 28) numpy array, then rescale to [0, 1] for rendering
        display_preprocessed = preprocessed_tensor.squeeze().numpy()
        display_preprocessed = (display_preprocessed - display_preprocessed.min()) / (
            display_preprocessed.max() - display_preprocessed.min() + 1e-8
        )

        # Run prediction on CPU (sub-millisecond for ~200K params)
        predicted_class, confidences = predict_from_image(model, image, device=DEVICE)
        max_confidence = max(confidences)

        # --- Two-column results layout ---
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("📸 Input Image")
            st.image(image, caption="Uploaded Image", width="stretch")
            st.image(
                display_preprocessed,
                caption="Preprocessed (28×28 grayscale — what the model sees)",
                width=150,
                clamp=True,
            )

        with col2:
            st.subheader("🎯 Prediction")

            # Primary prediction metric
            confidence_color = get_confidence_color(max_confidence)
            st.metric(
                label="Predicted Digit",
                value=str(predicted_class),
                delta=f"{max_confidence * 100:.1f}% confidence",
            )

            # Contextual feedback based on confidence
            if max_confidence < 0.5:
                st.warning(
                    "⚠️ Low confidence! The model is uncertain about this "
                    "prediction. Try a clearer image with better contrast."
                )
            elif max_confidence > 0.9:
                st.success("✅ High confidence prediction!")

        # --- Confidence distribution chart ---
        st.divider()
        st.subheader("📊 Confidence Distribution")
        display_confidence_chart(confidences)

        # Expandable detailed probabilities (text-based bar)
        with st.expander("View detailed probabilities"):
            for i, conf in enumerate(confidences):
                bar_length = int(conf * 50)
                bar = "█" * bar_length + "░" * (50 - bar_length)
                marker = " ← predicted" if i == predicted_class else ""
                st.text(f"  {i}: {bar} {conf * 100:5.1f}%{marker}")

        # --- Reset Button ---
        st.divider()
        st.button(
            "🔄 Clear & Test Another Image",
            on_click=reset_uploader,
            use_container_width=True,
        )

    except Exception as e:
        st.error(f"❌ Error processing image: {e}")
        st.markdown("Please try uploading a different image (PNG or JPG format).")

else:
    # Placeholder when no image is uploaded yet
    st.info("👆 Upload an image to get started!")

    st.markdown("---")
    st.markdown("### Example")
    st.markdown(
        "The model expects images similar to MNIST handwritten digits — "
        "dark digits on a light background, any size (will be resized to 28×28)."
    )
