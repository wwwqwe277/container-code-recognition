"""Sweep box_scale and TTA scales together for one model directory."""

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

for box_scale in (1.0, 1.04, 1.08):
    for scales in ((1.0,), (0.92, 1.08)):
        pipeline.config = replace(INFERENCE, box_scale=box_scale, tta_scales=scales)
        collected = _collect(pipeline, samples, collect_failures=False)
        metrics = evaluate_split(
            collected.targets,
            collected.predictions,
            INFERENCE.match_iou,
            image_pairs=collected.image_pairs,
        )
        print(
            f"box={box_scale:.2f} scales={scales} acc={float(metrics['whole_string_accuracy']):.4f} "
            f"cer={float(metrics['cer']):.4f} median={statistics.median(collected.latencies):.1f}ms",
            flush=True,
        )
