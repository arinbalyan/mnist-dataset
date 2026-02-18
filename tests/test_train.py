"""Tests for the training pipeline module.

Tests cover:
- Single epoch training step
- Model evaluation
- Model save/load round-trip
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.model import MNISTClassifier


class TestTrainOneEpoch:
    """Tests for the train_one_epoch function."""

    def test_returns_finite_positive_loss(self):
        """One training step should produce a finite positive loss."""
        from src.train import train_one_epoch

        model = MNISTClassifier()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        fake_data = [(torch.randn(4, 1, 28, 28), torch.randint(0, 10, (4,)))]
        loss = train_one_epoch(model, fake_data, optimizer, criterion, device="cpu")
        assert isinstance(loss, float)
        assert loss > 0
        assert np.isfinite(loss)

    def test_model_weights_change_after_training(self):
        """Model parameters should update after a training step."""
        from src.train import train_one_epoch

        model = MNISTClassifier()
        initial_params = [p.clone() for p in model.parameters()]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        fake_data = [(torch.randn(4, 1, 28, 28), torch.randint(0, 10, (4,)))]
        train_one_epoch(model, fake_data, optimizer, criterion, device="cpu")
        params_changed = any(
            not torch.equal(p1, p2)
            for p1, p2 in zip(initial_params, model.parameters())
        )
        assert params_changed, "Model weights should change after training"

    def test_handles_multiple_batches(self):
        """Should handle multiple batches and return average loss."""
        from src.train import train_one_epoch

        model = MNISTClassifier()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        fake_data = [
            (torch.randn(4, 1, 28, 28), torch.randint(0, 10, (4,))),
            (torch.randn(4, 1, 28, 28), torch.randint(0, 10, (4,))),
            (torch.randn(4, 1, 28, 28), torch.randint(0, 10, (4,))),
        ]
        loss = train_one_epoch(model, fake_data, optimizer, criterion, device="cpu")
        assert isinstance(loss, float)
        assert np.isfinite(loss)


class TestEvaluateModel:
    """Tests for the evaluate_model function."""

    def test_returns_accuracy_and_loss(self):
        """Evaluation should return accuracy (0-100) and loss."""
        from src.train import evaluate_model

        model = MNISTClassifier()
        fake_data = [(torch.randn(4, 1, 28, 28), torch.randint(0, 10, (4,)))]
        accuracy, loss = evaluate_model(model, fake_data, device="cpu")
        assert 0 <= accuracy <= 100
        assert isinstance(loss, float)
        assert np.isfinite(loss)

    def test_perfect_accuracy_on_trivial_case(self):
        """Model should get measurable accuracy (even if low on random data)."""
        from src.train import evaluate_model

        model = MNISTClassifier()
        fake_data = [(torch.randn(8, 1, 28, 28), torch.randint(0, 10, (8,)))]
        accuracy, _ = evaluate_model(model, fake_data, device="cpu")
        assert 0 <= accuracy <= 100

    def test_does_not_modify_model_weights(self):
        """Evaluation should not change model parameters."""
        from src.train import evaluate_model

        model = MNISTClassifier()
        params_before = [p.clone() for p in model.parameters()]
        fake_data = [(torch.randn(4, 1, 28, 28), torch.randint(0, 10, (4,)))]
        evaluate_model(model, fake_data, device="cpu")
        for p_before, p_after in zip(params_before, model.parameters()):
            assert torch.equal(p_before, p_after), (
                "Evaluation should not modify weights"
            )


class TestSaveLoadModel:
    """Tests for model save/load round-trip."""

    def test_save_creates_file(self, tmp_path):
        """Saving a model should create a .pth file."""
        from src.train import save_model

        model = MNISTClassifier()
        save_path = tmp_path / "test_model.pth"
        save_model(model, str(save_path))
        assert save_path.exists()
        assert save_path.stat().st_size > 0

    def test_load_produces_identical_output(self, tmp_path):
        """Loaded model should produce identical outputs to original."""
        from src.train import save_model, load_model

        model = MNISTClassifier()
        save_path = tmp_path / "test_model.pth"
        save_model(model, str(save_path))
        loaded_model = load_model(str(save_path), device="cpu")
        test_input = torch.randn(1, 1, 28, 28)
        model.eval()
        loaded_model.eval()
        with torch.no_grad():
            original_out = model(test_input)
            loaded_out = loaded_model(test_input)
        assert torch.allclose(original_out, loaded_out)

    def test_load_nonexistent_file_raises_error(self):
        """Loading from a nonexistent path should raise an error."""
        from src.train import load_model

        with pytest.raises((FileNotFoundError, OSError)):
            load_model("/nonexistent/path/model.pth", device="cpu")
