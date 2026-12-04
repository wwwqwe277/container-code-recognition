"""Tests for the eleven-slot recogniser network."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from ccr.charset import SLOT_SIZES  # noqa: E402
from ccr.rec.model import (  # noqa: E402
    ConvColumnEncoder,
    PositionalEncoding,
    SlotRecognizer,
    build_model,
    parameter_count,
)


def test_forward_returns_one_logit_block_per_slot() -> None:
    """The network produces eleven tensors with the right vocabulary sizes."""
    model = build_model(channels=16, model_dim=32, encoder_layers=1, decoder_layers=1, heads=2)
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 1, 48, 320))
    assert len(logits) == 11
    assert [tensor.shape for tensor in logits] == [(2, size) for size in SLOT_SIZES]


def test_predict_proba_is_normalised() -> None:
    """Every slot distribution sums to one."""
    model = build_model(channels=16, model_dim=32, encoder_layers=1, decoder_layers=1, heads=2)
    probabilities = model.predict_proba(torch.randn(1, 1, 48, 320))
    for tensor in probabilities:
        assert float(tensor.sum()) == pytest.approx(1.0, abs=1e-5)


def test_predict_proba_switches_to_eval_mode() -> None:
    """Inference must not leave dropout active."""
    model = build_model(channels=16, model_dim=32, encoder_layers=1, decoder_layers=1, heads=2)
    model.train()
    model.predict_proba(torch.randn(1, 1, 48, 320))
    assert not model.training


def test_column_encoder_reduces_height() -> None:
    """The backbone collapses the image height into a column sequence."""
    encoder = ConvColumnEncoder(channels=16)
    features = encoder(torch.randn(3, 1, 48, 320))
    assert features.shape[0] == 3
    assert features.shape[2] == encoder.out_channels
    assert features.shape[1] > 10


def test_positional_encoding_matches_sequence_length() -> None:
    """The table is sliced to the sequence length and varies with position."""
    encoding = PositionalEncoding(16)
    out = encoding(torch.zeros(2, 7, 16))
    assert out.shape == (2, 7, 16)
    assert not torch.allclose(out[:, 0], out[:, 1])


def test_parameter_count_is_positive() -> None:
    """A parameter count is reported for the reporting tables."""
    model = SlotRecognizer(channels=8, model_dim=16, encoder_layers=1, decoder_layers=1, heads=2)
    assert parameter_count(model) > 0


def test_build_model_ignores_unknown_overrides() -> None:
    """Unknown keyword arguments do not reach the constructor."""
    model = build_model(channels=8, model_dim=16, unknown_option=True)
    assert model.config["channels"] == 8
