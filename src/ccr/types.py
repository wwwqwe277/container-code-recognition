"""Shared dataclasses describing detections, ground truth and metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(slots=True)
class Target:
    """A ground-truth container number region."""

    quad: FloatArray
    text: str

    def as_list(self) -> list[list[float]]:
        """Return the quad as nested Python floats."""
        return [[float(x), float(y)] for x, y in self.quad]


@dataclass(slots=True)
class Prediction:
    """A single predicted container number region."""

    quad: FloatArray
    text: str
    score: float = 0.0
    rejected: bool = False
    slot_probs: list[FloatArray] | None = None
    raw_text: str = ""

    def as_dict(self) -> dict[str, object]:
        """Return the exact dictionary required by the submission contract."""
        return {
            "box": [[float(x), float(y)] for x, y in self.quad],
            "text": self.text,
            "score": float(self.score),
            "rejected": bool(self.rejected),
        }


@dataclass(slots=True)
class ImageSample:
    """One annotated image from the course dataset."""

    image_id: str
    path: str
    width: int
    height: int
    targets: list[Target]
    ignore_quads: list[FloatArray] = field(default_factory=list)


@dataclass(slots=True)
class RecognizerOutput:
    """Raw output of the recogniser for one rectified crop."""

    text: str
    score: float
    slot_probs: list[FloatArray]


@dataclass(slots=True)
class MatchRecord:
    """One ground-truth target matched (or not) to a prediction."""

    gt_index: int
    pred_index: int
    iou: float
    correct: bool
    rejected: bool
    pred_text: str
    gt_text: str

    def as_dict(self) -> dict[str, object]:
        """Return a JSON friendly representation."""
        return {
            "gt_index": self.gt_index,
            "pred_index": self.pred_index,
            "iou": round(self.iou, 4),
            "correct": self.correct,
            "rejected": self.rejected,
            "pred": self.pred_text,
            "gt": self.gt_text,
        }
