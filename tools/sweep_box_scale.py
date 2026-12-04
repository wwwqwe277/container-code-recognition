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
pipeline = load_pipeline(None, None)
best: tuple[float, float] | None = None
for scale in (1.05, 1.06, 1.07, 1.08, 1.09, 1.10, 1.11):
    pipeline.config = replace(INFERENCE, box_scale=scale)
    targets, predictions, _, _ = _collect(pipeline, samples, collect_failures=False)
    metrics = evaluate_split(targets, predictions, INFERENCE.match_iou)
    accuracy = float(metrics["whole_string_accuracy"])
    print(f"box_scale={scale:.2f} acc={accuracy:.4f} cer={float(metrics['cer']):.4f}")
    if best is None or accuracy > best[0]:
        best = (accuracy, scale)
print(f"best box_scale={best[1]:.2f} acc={best[0]:.4f}")
