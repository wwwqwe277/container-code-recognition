"""Sweep the rejection threshold and checksum strategy for the best config."""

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
base = {"box_scale": 1.00, "tta_scales": (0.92, 1.08)}

for tau in (0.0, 0.15, 0.30, 0.40):
    pipeline.config = replace(INFERENCE, reject_threshold=tau, **base)
    collected = _collect(pipeline, samples, collect_failures=False)
    metrics = evaluate_split(
        collected.targets, collected.predictions, INFERENCE.match_iou, image_pairs=collected.image_pairs
    )
    print(
        f"tau={tau:.2f} acc={float(metrics['whole_string_accuracy']):.4f} "
        f"cer={float(metrics['cer']):.4f} rej={float(metrics['reject_rate']):.4f}",
        flush=True,
    )

for strategy in ("check_digit", "none", "likelihood"):
    pipeline.config = replace(INFERENCE, checksum_repair=strategy, reject_threshold=0.3, **base)
    collected = _collect(pipeline, samples, collect_failures=False)
    metrics = evaluate_split(
        collected.targets, collected.predictions, INFERENCE.match_iou, image_pairs=collected.image_pairs
    )
    print(
        f"checksum={strategy} acc={float(metrics['whole_string_accuracy']):.4f} "
        f"cer={float(metrics['cer']):.4f} median={statistics.median(collected.latencies):.1f}ms",
        flush=True,
    )
