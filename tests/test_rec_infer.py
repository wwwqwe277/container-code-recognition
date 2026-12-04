"""Tests for the recogniser inference wrapper and the visualisation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ccr.rec.infer import SlotRecognizerRunner  # noqa: E402
from ccr.rec.model import build_model  # noqa: E402


@pytest.fixture()
def checkpoint(tmp_path: Path) -> Path:
    """Save a tiny randomly initialised checkpoint."""
    model = build_model(
        channels=8, model_dim=16, encoder_layers=1, decoder_layers=1, heads=2, dropout=0.0
    )
    path = tmp_path / "recognizer.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": {
                "channels": 8,
                "model_dim": 16,
                "encoder_layers": 1,
                "decoder_layers": 1,
                "heads": 2,
                "dropout": 0.0,
            },
            "height": 48,
            "width": 320,
            "mean": 127.5,
            "std": 64.0,
        },
        path,
    )
    return path


def test_runner_loads_metadata(checkpoint: Path) -> None:
    """The wrapper restores the input geometry from the checkpoint."""
    runner = SlotRecognizerRunner(checkpoint, "cpu")
    assert (runner.height, runner.width) == (48, 320)


def test_runner_recognises_a_gray_crop(checkpoint: Path) -> None:
    """A grayscale crop yields an 11-character string with eleven slot vectors."""
    runner = SlotRecognizerRunner(checkpoint, "cpu")
    crop = np.zeros((48, 320), dtype=np.uint8)
    output = runner.recognize(crop)
    assert len(output.text) == 11
    assert 0.0 <= output.score <= 1.0
    assert len(output.slot_probs) == 11


def test_runner_resizes_a_mismatched_crop(checkpoint: Path) -> None:
    """A differently sized crop is resized automatically."""
    runner = SlotRecognizerRunner(checkpoint, "cpu")
    output = runner.recognize(np.zeros((24, 160), dtype=np.uint8))
    assert len(output.text) == 11


def test_runner_accepts_colour_input(checkpoint: Path) -> None:
    """A three channel crop is converted to grayscale first."""
    runner = SlotRecognizerRunner(checkpoint, "cpu")
    output = runner.recognize(np.zeros((48, 320, 3), dtype=np.uint8))
    assert len(output.text) == 11


def test_preprocess_returns_a_normalised_tensor(checkpoint: Path) -> None:
    """The preprocessing produces a ``(1, 1, H, W)`` tensor."""
    runner = SlotRecognizerRunner(checkpoint, "cpu")
    tensor = runner.preprocess(np.zeros((48, 320), dtype=np.uint8))
    assert tuple(tensor.shape) == (1, 1, 48, 320)
    assert float(tensor.mean()) < 0.0
