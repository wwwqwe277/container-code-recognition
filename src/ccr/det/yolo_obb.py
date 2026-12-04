"""Oriented text-region detection built on Ultralytics YOLO-OBB.

Container numbers are long, thin and often rotated tens of degrees away from the
image axes, so an axis-aligned box would already lose most of its intersection
over union against the quadrilateral ground truth.  YOLO-OBB regresses the four
corners directly, which feeds the perspective rectification in
:mod:`ccr.imageops` without an intermediate approximation.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ..config import DETECTOR, DetectorConfig


class YoloObbDetector:
    """Thin wrapper that returns ordered quads instead of Ultralytics results."""

    def __init__(
        self,
        weights: str | Path,
        device: str = "cpu",
        config: DetectorConfig = DETECTOR,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device = device
        self.image_size = config.image_size
        self.conf = config.conf_threshold
        self.iou = config.iou_threshold
        self.max_det = config.max_detections

    def detect(self, image: npt.NDArray[np.uint8]) -> list[tuple[npt.NDArray[np.float64], float]]:
        """Return ``[(quad, confidence), ...]`` for every detected text region."""
        results = self.model.predict(
            source=image,
            imgsz=self.image_size,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        out: list[tuple[npt.NDArray[np.float64], float]] = []
        for result in results:
            obb = getattr(result, "obb", None)
            if obb is None or len(obb) == 0:
                continue
            corners = obb.xyxyxyxy.cpu().numpy()
            confidences = obb.conf.cpu().numpy()
            for quad, confidence in zip(corners, confidences, strict=True):
                out.append((np.asarray(quad, dtype=np.float64).reshape(4, 2), float(confidence)))
        return out


def train_detector(
    data_yaml: str | Path,
    config: DetectorConfig = DETECTOR,
    project_dir: str | Path | None = None,
    device: str | None = None,
    overrides: dict[str, object] | None = None,
) -> Path:
    """Fine-tune YOLO-OBB on the derived dataset and return the best checkpoint."""
    from ultralytics import YOLO

    from ..config import resolve_device

    runtime = resolve_device(device)
    model = YOLO(config.weights)
    run_dir = Path(project_dir) if project_dir is not None else Path("runs")
    arguments: dict[str, object] = {
        "data": str(data_yaml),
        "epochs": config.epochs,
        "imgsz": config.image_size,
        "batch": config.batch_size,
        "patience": config.patience,
        "device": 0 if runtime == "cuda" else "cpu",
        "project": str(run_dir),
        "name": config.name,
        "exist_ok": True,
        "verbose": True,
        "seed": 0,
        "deterministic": False,
        "amp": True,
        "degrees": 15.0,
        "translate": 0.1,
        "scale": 0.3,
        "shear": 5.0,
        "perspective": 0.0005,
        "fliplr": 0.5,
        "flipud": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.5,
        "hsv_v": 0.5,
        "mosaic": 0.5,
        "close_mosaic": 20,
        "workers": 0,
    }
    if overrides:
        arguments.update(overrides)
    model.train(**arguments)
    best = run_dir / config.name / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"training finished but {best} is missing")
    return best


def evaluate_detector(
    weights: str | Path,
    data_yaml: str | Path,
    device: str | None = None,
    image_size: int = 1024,
) -> dict[str, float]:
    """Run Ultralytics validation and return mAP style statistics."""
    from ultralytics import YOLO

    from ..config import resolve_device

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        imgsz=image_size,
        device=0 if resolve_device(device) == "cuda" else "cpu",
        verbose=False,
    )
    box = getattr(metrics, "box", None)
    result: dict[str, float] = {}
    if box is not None:
        result["map50"] = float(box.map50)
        result["map50_95"] = float(box.map)
        result["precision"] = float(box.mp)
        result["recall"] = float(box.mr)
    return result


def boxes_to_quads(predictions: Sequence[object]) -> list[npt.NDArray[np.float64]]:
    """Convert a sequence of ``(N, 8)`` coordinate arrays into quad arrays."""
    quads: list[npt.NDArray[np.float64]] = []
    for item in predictions:
        array = np.asarray(item, dtype=np.float64).reshape(-1, 8)
        quads.extend(array.reshape(4, 2)[None, ...][i] for i in range(array.shape[0]))
    return quads
