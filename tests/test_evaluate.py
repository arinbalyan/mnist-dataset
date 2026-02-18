"""Tests for the evaluation and visualization module.

Tests cover:
- Classification metrics computation
- Confusion matrix generation
- Chart/plot file generation
"""

import numpy as np
import pytest


class TestComputeClassificationMetrics:
    """Tests for classification metrics computation."""

    def test_returns_dict_with_accuracy(self):
        """Should return a dict containing accuracy."""
        from src.evaluate import compute_classification_metrics

        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 1, 0, 1, 2]
        report = compute_classification_metrics(y_true, y_pred)
        assert isinstance(report, dict)
        assert "accuracy" in report
        assert 0 <= report["accuracy"] <= 1.0

    def test_perfect_predictions_give_full_accuracy(self):
        """Perfect predictions should yield accuracy of 1.0."""
        from src.evaluate import compute_classification_metrics

        y_true = [0, 1, 2, 3, 4]
        y_pred = [0, 1, 2, 3, 4]
        report = compute_classification_metrics(y_true, y_pred)
        assert report["accuracy"] == 1.0

    def test_contains_per_class_metrics(self):
        """Should contain precision, recall, f1 for each class."""
        from src.evaluate import compute_classification_metrics

        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 1, 0, 1, 2]
        report = compute_classification_metrics(y_true, y_pred)
        # Check that per-class entries exist (as string keys)
        assert "0" in report
        assert "precision" in report["0"]
        assert "recall" in report["0"]
        assert "f1-score" in report["0"]


class TestComputeConfusionMatrix:
    """Tests for confusion matrix computation."""

    def test_returns_correct_shape(self):
        """Confusion matrix should be (num_classes, num_classes)."""
        from src.evaluate import compute_confusion_matrix

        y_true = list(range(10))
        y_pred = list(range(10))
        cm = compute_confusion_matrix(y_true, y_pred, num_classes=10)
        assert cm.shape == (10, 10)

    def test_diagonal_for_perfect_predictions(self):
        """Perfect predictions should have non-zero diagonal only."""
        from src.evaluate import compute_confusion_matrix

        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 0, 1, 1, 2, 2]
        cm = compute_confusion_matrix(y_true, y_pred, num_classes=3)
        assert np.trace(cm) == cm.sum()  # all values on diagonal

    def test_total_equals_sample_count(self):
        """Sum of confusion matrix should equal number of samples."""
        from src.evaluate import compute_confusion_matrix

        y_true = [0, 1, 2, 0, 1]
        y_pred = [0, 2, 2, 1, 1]
        cm = compute_confusion_matrix(y_true, y_pred, num_classes=3)
        assert cm.sum() == 5


class TestPlotConfusionMatrix:
    """Tests for confusion matrix visualization."""

    def test_saves_file(self, tmp_path):
        """Should save confusion matrix heatmap to file."""
        from src.evaluate import plot_confusion_matrix

        cm = np.eye(10, dtype=int)
        output_path = tmp_path / "cm.png"
        plot_confusion_matrix(cm, save_path=str(output_path))
        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_file_is_valid_image(self, tmp_path):
        """Saved file should be a valid PNG image."""
        from src.evaluate import plot_confusion_matrix
        from PIL import Image

        cm = np.eye(10, dtype=int) * 5
        output_path = tmp_path / "cm.png"
        plot_confusion_matrix(cm, save_path=str(output_path))
        img = Image.open(output_path)
        assert img.format == "PNG"


class TestPlotTrainingCurves:
    """Tests for training curves visualization."""

    def test_saves_file(self, tmp_path):
        """Should save loss/accuracy curves to file."""
        from src.evaluate import plot_training_curves

        history = {
            "train_loss": [2.3, 1.5, 0.8, 0.4],
            "val_loss": [2.1, 1.3, 0.7, 0.5],
            "train_acc": [10.0, 50.0, 80.0, 90.0],
            "val_acc": [15.0, 55.0, 78.0, 88.0],
        }
        output_path = tmp_path / "curves.png"
        plot_training_curves(history, save_path=str(output_path))
        assert output_path.exists()
        assert output_path.stat().st_size > 0


class TestPlotSamplePredictions:
    """Tests for sample predictions grid visualization."""

    def test_saves_file(self, tmp_path):
        """Should save grid of sample predictions to file."""
        from src.evaluate import plot_sample_predictions

        images = [np.random.rand(28, 28) for _ in range(9)]
        true_labels = list(range(9))
        pred_labels = list(range(9))
        output_path = tmp_path / "samples.png"
        plot_sample_predictions(
            images, true_labels, pred_labels, save_path=str(output_path)
        )
        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_handles_mismatched_predictions(self, tmp_path):
        """Should visually distinguish correct vs incorrect predictions."""
        from src.evaluate import plot_sample_predictions

        images = [np.random.rand(28, 28) for _ in range(9)]
        true_labels = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        pred_labels = [0, 1, 9, 3, 4, 9, 6, 7, 9]  # 3 wrong
        output_path = tmp_path / "samples_mismatch.png"
        plot_sample_predictions(
            images, true_labels, pred_labels, save_path=str(output_path)
        )
        assert output_path.exists()
