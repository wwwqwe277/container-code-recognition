"""Sweep the detector-box calibration factor on the validation split.

The recogniser is trained on ground-truth quads *and* detector quads, so a small
systematic scale error in the detector boxes is already partly absorbed.  This
script measures whether an explicit correction on top still helps.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.config import DATA, INFERENCE
from ccr.dataset import load_split
from ccr.evaluate import _collect
from ccr.metrics import evaluate_split
from ccr.pipeline import load_pipeline

samples = load_split("val", DATA)
model_dir = sys.argv[1] if len(sys.argv) > 1 else None
scales = (
    tuple(float(v) for v in sys.argv[2].split(","))
    if len(sys.argv) > 2
    else (0.92, 0.96, 1.0, 1.04, 1.08, 1.12)
)
pipeline = load_pipeline(model_dir, None)
best: tuple[float, float] | None = None
for scale in scales:
    pipeline.config = replace(INFERENCE, box_scale=scale)
    collected = _collect(pipeline, samples, collect_failures=False)
    targets, predictions = collected.targets, collected.predictions
    metrics = evaluate_split(
        targets, predictions, INFERENCE.match_iou, image_pairs=collected.image_pairs
    )
    accuracy = float(metrics["whole_string_accuracy"])
    print(f"box_scale={scale:.2f} acc={accuracy:.4f} cer={float(metrics['cer']):.4f}")
    if best is None or accuracy > best[0]:
        best = (accuracy, scale)
print(f"best box_scale={best[1]:.2f} acc={best[0]:.4f}")
