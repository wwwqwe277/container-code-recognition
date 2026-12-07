"""Evaluate one model directory under several TTA scale settings."""

from __future__ import annotations

import statistics
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, "src")

from ccr.config import DATA, INFERENCE
from ccr.dataset import load_split
from ccr.evaluate import _collect
from ccr.metrics import evaluate_split
from ccr.pipeline import load_pipeline

model_dir = sys.argv[1] if len(sys.argv) > 1 else "models"
settings = [(1.0,), (0.92, 1.08), (0.9, 1.0, 1.1)]

samples = load_split("val", DATA)
for scales in settings:
    pipeline = load_pipeline(None if model_dir == "models" else model_dir, None)
    pipeline.config = replace(INFERENCE, tta_scales=scales)
    collected = _collect(pipeline, samples, collect_failures=False)
    metrics = evaluate_split(
        collected.targets,
        collected.predictions,
        INFERENCE.match_iou,
        image_pairs=collected.image_pairs,
    )
    median = statistics.median(collected.latencies)
    print(
        f"scales={scales} acc={float(metrics['whole_string_accuracy']):.4f} "
        f"cer={float(metrics['cer']):.4f} median={median:.1f}ms",
        flush=True,
    )
