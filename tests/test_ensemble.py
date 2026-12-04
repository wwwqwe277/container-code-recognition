"""Tests for the probability-averaging recogniser ensemble."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ccr.rec.ensemble import EnsembleRunner  # noqa: E402
from ccr.rec.model import build_model  # noqa: E402

CONFIG = {
    "channels": 8,
    "model_dim": 16,
    "encoder_layers": 1,
    "decoder_layers": 1,
    "heads": 2,
    "dropout": 0.0,
}


def _checkpoint(path: Path, seed: int) -> Path:
    """Save a tiny checkpoint with a given seed."""
    torch.manual_seed(seed)
    model = build_model(**CONFIG)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": CONFIG,
            "height": 48,
            "width": 320,
            "mean": 127.5,
            "std": 64.0,
        },
        path,
    )
    return path


def test_ensemble_requires_members(tmp_path: Path) -> None:
    """An empty member list is rejected."""
    with pytest.raises(ValueError, match="at least one"):
        EnsembleRunner([], "cpu")


def test_ensemble_recognises(tmp_path: Path) -> None:
    """Averaging two members yields a valid reading."""
    members = [_checkpoint(tmp_path / "a.pt", 1), _checkpoint(tmp_path / "b.pt", 2)]
    runner = EnsembleRunner(members, "cpu")
    assert len(runner) == 2
    output = runner.recognize(np.zeros((48, 320), dtype=np.uint8))
    assert len(output.text) == 11
    assert 0.0 <= output.score <= 1.0
    assert len(output.slot_probs) == 11


def test_ensemble_rejects_mismatched_geometry(tmp_path: Path) -> None:
    """Members must agree on the input size."""
    first = _checkpoint(tmp_path / "a.pt", 1)
    payload = torch.load(first, map_location="cpu", weights_only=False)
    payload["height"] = 32
    second = tmp_path / "b.pt"
    torch.save(payload, second)
    with pytest.raises(ValueError, match="geometry"):
        EnsembleRunner([first, second], "cpu")


def test_single_member_ensemble_matches_its_member(tmp_path: Path) -> None:
    """A one-member ensemble is identical to that member."""
    from ccr.rec.infer import SlotRecognizerRunner

    checkpoint = _checkpoint(tmp_path / "a.pt", 3)
    crop = np.full((48, 320), 90, dtype=np.uint8)
    ensemble = EnsembleRunner([checkpoint], "cpu")
    single = SlotRecognizerRunner(checkpoint, "cpu")
    assert ensemble.recognize(crop).text == single.recognize(crop).text
