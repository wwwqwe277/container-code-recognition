"""Explore more TTA scale sets for the best configuration."""

from __future__ import annotations

import statistics
import sys
from dataclasses import replace

sys.path.insert(0, "src")

from ccr.config import DATA, INFERENCE
from ccr.dataset import load_split
from ccr.evaluate import _collect
from ccr.metrics import evaluate_split
from ccr.pipeline import load_pipeline

model_dir = sys.argv[1]
samples = load_split("val", DATA)
pipeline = load_pipeline(model_dir, None)
SETS = [
    (0.95, 1.05, 1.15),
    (0.95, 1.05, 1.10),
    (0.95, 1.05, 1.20),
    (0.92, 1.02, 1.12),
    (0.90, 1.00, 1.10, 1.20),
    (0.95, 1.05, 1.15, 1.25),
]
for scales in SETS:
    pipeline.config = replace(
        INFERENCE, box_scale=1.04, tta_scales=scales, reject_threshold=0.15
    )
    collected = _collect(pipeline, samples, collect_failures=False)
    metrics = evaluate_split(
        collected.targets, collected.predictions, INFERENCE.match_iou, image_pairs=collected.image_pairs
    )
    print(
        f"scales={scales} acc={float(metrics['whole_string_accuracy']):.4f} "
        f"cer={float(metrics['cer']):.4f} n={metrics['n_correct']} "
        f"median={statistics.median(collected.latencies):.1f}ms",
        flush=True,
    )
