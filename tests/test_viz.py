"""Tests for the report/visualisation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ccr.types import Prediction, Target
from ccr.viz import crop_from_predictions, crops_grid, draw_predictions


def _quad(offset: float = 0.0) -> np.ndarray:
    """A 100x20 rectangle."""
    return np.array(
        [
            [10.0 + offset, 10.0],
            [110.0 + offset, 10.0],
            [110.0 + offset, 30.0],
            [10.0 + offset, 30.0],
        ]
    )


def _image() -> np.ndarray:
    """A 240x400 RGB image."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(240, 400, 3), dtype=np.uint8)


def test_draw_predictions_writes_a_png(tmp_path: Path) -> None:
    """The renderer produces a file of the original size."""
    from PIL import Image

    out = draw_predictions(
        _image(),
        [Prediction(quad=_quad(), text="CSQU3054383", score=0.9)],
        [Target(quad=_quad(), text="CSQU3054383")],
        tmp_path / "figure.png",
        title="demo",
    )
    assert out.exists()
    with Image.open(out) as handle:
        assert handle.size == (400, 240)


def test_draw_predictions_colours_rejected(tmp_path: Path) -> None:
    """Rejected predictions are still drawn."""
    out = draw_predictions(
        _image(),
        [Prediction(quad=_quad(), text="CSQU3054384", score=0.1, rejected=True)],
        None,
        tmp_path / "bad.png",
    )
    assert out.exists()


def test_crops_grid_requires_input(tmp_path: Path) -> None:
    """An empty list is rejected."""
    import pytest

    with pytest.raises(ValueError, match="no crops"):
        crops_grid([], [], tmp_path / "grid.png")


def test_crops_grid_writes_rows(tmp_path: Path) -> None:
    """Two crops on two columns produce a taller canvas than a single crop."""
    from PIL import Image

    crops = [np.zeros((48, 320), dtype=np.uint8), np.full((48, 320), 200, dtype=np.uint8)]
    out = crops_grid(crops, ["a", "b"], tmp_path / "grid.png", columns=2, scale=1)
    assert out.exists()
    with Image.open(out) as handle:
        assert handle.width == 640
        assert handle.height > 48


def test_crop_from_predictions_shape() -> None:
    """The helper returns the canonical strip."""
    crop = crop_from_predictions(_image(), _quad())
    assert crop.shape == (48, 320, 3)
