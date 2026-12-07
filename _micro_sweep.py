"""Micro-tune box scale for the best member subset."""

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

best: tuple[float, float, tuple[float, ...]] = (0.0, 0.0, (1.0,))
for box_scale in (1.02, 1.03, 1.04, 1.05, 1.06):
    for scales in ((0.95, 1.05),):
        pipeline.config = replace(
            INFERENCE, box_scale=box_scale, tta_scales=scales, reject_threshold=0.15
        )
        collected = _collect(pipeline, samples, collect_failures=False)
        metrics = evaluate_split(
            collected.targets,
            collected.predictions,
            INFERENCE.match_iou,
            image_pairs=collected.image_pairs,
        )
        accuracy = float(metrics["whole_string_accuracy"])
        print(
            f"box={box_scale:.2f} scales={scales} acc={accuracy:.4f} "
            f"cer={float(metrics['cer']):.4f} n={metrics['n_correct']} "
            f"median={statistics.median(collected.latencies):.1f}ms",
            flush=True,
        )
        if accuracy > best[0]:
            best = (accuracy, box_scale, scales)

for scales in ((0.93, 1.07), (0.96, 1.04), (0.95, 1.05, 1.15), (0.90, 0.95, 1.05)):
    pipeline.config = replace(
        INFERENCE, box_scale=best[1] or 1.04, tta_scales=scales, reject_threshold=0.15
    )
    collected = _collect(pipeline, samples, collect_failures=False)
    metrics = evaluate_split(
        collected.targets, collected.predictions, INFERENCE.match_iou, image_pairs=collected.image_pairs
    )
    print(
        f"box={best[1]:.2f} scales={scales} acc={float(metrics['whole_string_accuracy']):.4f} "
        f"cer={float(metrics['cer']):.4f} n={metrics['n_correct']} "
        f"median={statistics.median(collected.latencies):.1f}ms",
        flush=True,
    )
print(f"BEST box={best[1]:.2f} scales={best[2]} acc={best[0]:.4f}")
