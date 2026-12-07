"""Tests for the ImageNet-pretrained stem recogniser."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ccr.charset import SLOT_SIZES  # noqa: E402
from ccr.rec.pretrained import (  # noqa: E402
    PretrainedEncoder,
    build_pretrained_model,
    parameter_count,
)


def test_forward_returns_one_logit_block_per_slot() -> None:
    """The head is the same eleven-slot decode, so shapes must match."""
    model = build_pretrained_model(
        model_dim=32, encoder_layers=1, decoder_layers=1, heads=2, pretrained=False
    )
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 1, 48, 320))
    assert len(logits) == 11
    assert [tuple(t.shape) for t in logits] == [(2, size) for size in SLOT_SIZES]


def test_encoder_accepts_grayscale_and_rgb() -> None:
    """A one channel strip is replicated to the three channels ResNet expects."""
    encoder = PretrainedEncoder(pretrained=False, model_dim=16)
    gray = encoder(torch.randn(1, 1, 48, 320))
    rgb = encoder(torch.randn(1, 3, 48, 320))
    assert gray.shape == rgb.shape
    assert gray.shape[0] == 1
    assert gray.shape[2] == 16
    assert gray.shape[1] > 10


def test_predict_proba_normalises() -> None:
    """Every slot distribution sums to one, like the from-scratch model."""
    model = build_pretrained_model(
        model_dim=32, encoder_layers=1, decoder_layers=1, heads=2, pretrained=False
    )
    for tensor in model.predict_proba(torch.randn(1, 1, 48, 320)):
        assert float(tensor.sum()) == pytest.approx(1.0, abs=1e-5)


def test_parameter_count_is_reported() -> None:
    """The pretrained variant has a parameter count for the report tables."""
    model = build_pretrained_model(
        model_dim=32, encoder_layers=1, decoder_layers=1, heads=2, pretrained=False
    )
    assert parameter_count(model) > 0


def test_runner_loads_a_pretrained_checkpoint(tmp_path: Path) -> None:
    """``SlotRecognizerRunner`` picks the builder from the architecture tag."""
    import numpy as np

    from ccr.rec.infer import SlotRecognizerRunner

    model = build_pretrained_model(
        model_dim=32, encoder_layers=1, decoder_layers=1, heads=2, pretrained=False
    )
    path = tmp_path / "pretrained.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": dict(model.config),
            "architecture": "pretrained",
            "height": 48,
            "width": 320,
            "mean": 127.5,
            "std": 64.0,
        },
        path,
    )
    runner = SlotRecognizerRunner(path, "cpu")
    output = runner.recognize(np.zeros((48, 320), dtype=np.uint8))
    assert len(output.text) == 11
