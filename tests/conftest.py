"""Make ``src`` importable when the package is not pip-installed."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from ccr.types import ImageSample, Prediction, Target  # noqa: E402


@pytest.fixture()
def rect() -> np.ndarray:
    """A 100x20 rectangle at (10, 10)."""
    return np.array([[10.0, 10.0], [110.0, 10.0], [110.0, 30.0], [10.0, 30.0]])


@pytest.fixture()
def sample(rect: np.ndarray) -> ImageSample:
    """A synthetic sample with one target and one ignore region."""
    return ImageSample(
        image_id="ctr_train_000001.jpg",
        path="unused.jpg",
        width=640,
        height=480,
        targets=[Target(quad=rect, text="CSQU3054383")],
        ignore_quads=[np.array([[200.0, 200.0], [240.0, 200.0], [240.0, 220.0], [200.0, 220.0]])],
    )


@pytest.fixture()
def prediction(rect: np.ndarray) -> Prediction:
    """A perfectly matched prediction."""
    return Prediction(quad=rect, text="CSQU3054383", score=0.99)
