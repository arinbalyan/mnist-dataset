"""Tests for the MNIST CNN model architecture.

Verifies output shape, parameter count, and output validity.
"""

import torch

from src.model import MNISTClassifier


class TestMNISTClassifierArchitecture:
    """Tests for CNN architecture correctness."""

    def test_output_shape_matches_num_classes(self, sample_batch):
        """CNN should output (batch_size, 10) for MNIST input."""
        model = MNISTClassifier()
        model.eval()
        with torch.no_grad():
            output = model(sample_batch)
        assert output.shape == (8, 10), f"Expected shape (8, 10), got {output.shape}"

    def test_single_input_output_shape(self, single_input):
        """CNN should handle single image input correctly."""
        model = MNISTClassifier()
        model.eval()
        with torch.no_grad():
            output = model(single_input)
        assert output.shape == (1, 10), f"Expected shape (1, 10), got {output.shape}"

    def test_parameter_count_is_reasonable(self):
        """Model should have < 500K params (lightweight for MNIST)."""
        model = MNISTClassifier()
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params < 500_000, (
            f"Model too large: {total_params} params (max 500K)"
        )
        assert total_params > 10_000, (
            f"Model too small: {total_params} params (min 10K)"
        )

    def test_output_is_finite_logits(self, sample_batch):
        """Output should be finite real numbers (valid logits)."""
        model = MNISTClassifier()
        model.eval()
        with torch.no_grad():
            output = model(sample_batch)
        assert torch.isfinite(output).all(), "Output contains NaN or Inf values"

    def test_output_has_ten_classes(self, sample_batch):
        """Output dimension 1 should always be 10 (digits 0-9)."""
        model = MNISTClassifier()
        model.eval()
        with torch.no_grad():
            output = model(sample_batch)
        assert output.shape[1] == 10, (
            f"Expected 10 output classes, got {output.shape[1]}"
        )

    def test_model_is_deterministic_in_eval_mode(self, single_input):
        """Same input should produce same output in eval mode."""
        model = MNISTClassifier()
        model.eval()
        with torch.no_grad():
            output1 = model(single_input)
            output2 = model(single_input)
        assert torch.allclose(output1, output2), (
            "Model produces different outputs for same input in eval mode"
        )
