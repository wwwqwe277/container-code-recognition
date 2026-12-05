"""Sweep the rejection threshold on the validation split."""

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
best = None
for tau in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
    pipeline.config = replace(INFERENCE, reject_threshold=tau)
    collected = _collect(pipeline, samples, collect_failures=False)
    targets, predictions = collected.targets, collected.predictions
    metrics = evaluate_split(
        targets, predictions, INFERENCE.match_iou, image_pairs=collected.image_pairs
    )
    accuracy = float(metrics["whole_string_accuracy"])
    reject = float(metrics["reject_rate"])
    print(
        f"tau={tau:.2f} acc={accuracy:.4f} cer={float(metrics['cer']):.4f} "
        f"rej={reject:.4f} correct={metrics['n_correct']}"
    )
    if reject <= INFERENCE.max_reject_rate and (best is None or accuracy > best[1]):
        best = (tau, accuracy, reject)
print("best under 8% reject cap:", best)
