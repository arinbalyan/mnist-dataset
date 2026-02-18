"""Tests for the prediction module.

Tests cover:
- Prediction output format (class index + probabilities)
- Probability distribution validity
- End-to-end prediction from PIL image
"""

import numpy as np
import pytest
import torch
from PIL import Image

from src.model import MNISTClassifier


class TestPredict:
    """Tests for the predict function."""

    def test_returns_class_and_probabilities(self):
        """Prediction should return (class_index, probability_list)."""
        from src.predict import predict

        model = MNISTClassifier()
        model.eval()
        fake_input = torch.randn(1, 1, 28, 28)
        predicted_class, confidences = predict(model, fake_input, device="cpu")
        assert isinstance(predicted_class, int)
        assert isinstance(confidences, list)
        assert 0 <= predicted_class <= 9
        assert len(confidences) == 10

    def test_probabilities_sum_to_one(self):
        """Confidence scores should form a valid probability distribution."""
        from src.predict import predict

        model = MNISTClassifier()
        model.eval()
        fake_input = torch.randn(1, 1, 28, 28)
        _, confidences = predict(model, fake_input, device="cpu")
        assert abs(sum(confidences) - 1.0) < 1e-5
        assert all(0 <= c <= 1 for c in confidences)

    def test_predicted_class_matches_highest_confidence(self):
        """Predicted class should be the one with highest probability."""
        from src.predict import predict

        model = MNISTClassifier()
        model.eval()
        fake_input = torch.randn(1, 1, 28, 28)
        predicted_class, confidences = predict(model, fake_input, device="cpu")
        assert predicted_class == confidences.index(max(confidences))

    def test_deterministic_predictions(self):
        """Same input should produce same prediction."""
        from src.predict import predict

        model = MNISTClassifier()
        model.eval()
        fake_input = torch.randn(1, 1, 28, 28)
        class1, conf1 = predict(model, fake_input, device="cpu")
        class2, conf2 = predict(model, fake_input, device="cpu")
        assert class1 == class2
        assert conf1 == conf2


class TestPredictFromImage:
    """Tests for end-to-end image prediction."""

    def test_accepts_grayscale_pil_image(self):
        """Should accept a grayscale PIL image and return prediction."""
        from src.predict import predict_from_image

        model = MNISTClassifier()
        fake_image = Image.fromarray(
            np.random.randint(0, 255, (28, 28), dtype=np.uint8), mode="L"
        )
        predicted_class, confidences = predict_from_image(
            model, fake_image, device="cpu"
        )
        assert 0 <= predicted_class <= 9
        assert len(confidences) == 10

    def test_accepts_rgb_pil_image(self):
        """Should handle RGB images by converting to grayscale."""
        from src.predict import predict_from_image

        model = MNISTClassifier()
        fake_image = Image.fromarray(
            np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8), mode="RGB"
        )
        predicted_class, confidences = predict_from_image(
            model, fake_image, device="cpu"
        )
        assert 0 <= predicted_class <= 9
        assert len(confidences) == 10

    def test_accepts_different_sized_images(self):
        """Should handle images of any size by resizing."""
        from src.predict import predict_from_image

        model = MNISTClassifier()
        large_image = Image.fromarray(
            np.random.randint(0, 255, (200, 300), dtype=np.uint8), mode="L"
        )
        predicted_class, confidences = predict_from_image(
            model, large_image, device="cpu"
        )
        assert 0 <= predicted_class <= 9
        assert len(confidences) == 10
