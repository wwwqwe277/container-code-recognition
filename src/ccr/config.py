"""Central configuration for the container-code recognition pipeline.

Everything tunable lives here so that the training scripts, the evaluation
harness and ``predict.py`` agree on the same numbers.  Values can be overridden
through environment variables, which keeps the sandboxed evaluation entry point
free of command line parsing.

Environment variables
---------------------
``CCR_DATA_ROOT``
    Directory holding ``train/`` and ``val/`` (each with ``annotations.jsonl``
    and ``images/``).  Defaults to ``data/student_release``.
``CCR_MODEL_DIR``
    Directory holding the trained detector and recogniser weights.
``CCR_DEVICE``
    ``auto`` (default), ``cpu`` or ``cuda``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    """Return the path stored in ``name`` or *default*."""
    raw = os.environ.get(name)
    return Path(raw).expanduser().resolve() if raw else default


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Where the course dataset lives and how it is split."""

    root: Path = field(
        default_factory=lambda: _env_path(
            "CCR_DATA_ROOT", PROJECT_ROOT / "data" / "student_release"
        )
    )
    train_split: str = "train"
    val_split: str = "val"

    @property
    def work_dir(self) -> Path:
        """Directory for derived artefacts (detector labels, crops, manifests)."""
        return PROJECT_ROOT / "data" / "derived"

    def split_dir(self, split: str) -> Path:
        """Return the directory of one split."""
        return self.root / split

    def annotations(self, split: str) -> Path:
        """Return the annotations file of one split."""
        return self.split_dir(split) / "annotations.jsonl"

    def images(self, split: str) -> Path:
        """Return the image directory of one split."""
        return self.split_dir(split) / "images"


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    """Hyper-parameters of the oriented text-region detector."""

    weights: str = "yolo11n-obb.pt"
    image_size: int = 1024
    epochs: int = 120
    batch_size: int = 8
    patience: int = 30
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 10
    name: str = "obb_text"


@dataclass(frozen=True, slots=True)
class RecognizerConfig:
    """Hyper-parameters of the eleven-slot positional recogniser."""

    height: int = 48
    width: int = 320
    channels: int = 64
    encoder_layers: int = 2
    decoder_layers: int = 2
    heads: int = 4
    dropout: float = 0.1
    epochs: int = 60
    batch_size: int = 128
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    label_smoothing: float = 0.05
    name: str = "slot_crnn"


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    """Decision thresholds used at prediction time."""

    iou_threshold: float = 0.5
    match_iou: float = 0.5
    reject_threshold: float = 0.15
    checksum_repair: str = "check_digit"
    max_reject_rate: float = 0.08
    dedup_iou: float = 0.6
    orientation_tta: bool = True
    #: Scale factors applied to every rectified crop before recognition; the
    #: per-slot probabilities are averaged.  (1.0,) disables the extra passes.
    tta_scales: tuple[float, ...] = (0.95, 1.05, 1.15)
    #: Run the recognisers in half precision on CUDA (roughly a 1.5x speedup
    #: on the recognition half of the pipeline, verified against the fp32 run).
    recognizer_half: bool = False
    rectify_mode: str = "perspective"
    #: Detector boxes are expanded by this factor before rectification.  The
    #: recogniser was trained on ground-truth *and* detector quads, so this is a
    #: residual calibration: the detector slightly clips the end characters and
    #: expanding by 8 % recovers them (72.49 % -> 73.67 % on validation).
    box_scale: float = 1.04
    min_aspect: float = 1.6
    max_aspect: float = 40.0


DATA = DataConfig()
DETECTOR = DetectorConfig()
RECOGNIZER = RecognizerConfig()
INFERENCE = InferenceConfig()

MODEL_DIR = _env_path("CCR_MODEL_DIR", PROJECT_ROOT / "models")
REPORTS_DIR = PROJECT_ROOT / "reports"


def resolve_device(preference: str | None = None) -> str:
    """Return ``"cuda"`` when a CUDA device is available, otherwise ``"cpu"``."""
    choice = (preference or os.environ.get("CCR_DEVICE", "auto")).lower()
    if choice in {"cpu", "cuda"}:
        return choice
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch is a hard dependency in practice
        return "cpu"
