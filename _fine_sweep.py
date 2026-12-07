"""Fine grid search over the inference knobs for the final configuration."""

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

best: tuple[float, str] = (0.0, "")
for box_scale in (1.00, 1.02, 1.04):
    for scales in ((0.92, 1.08), (0.95, 1.05), (0.90, 1.10)):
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
        label = f"box={box_scale:.2f} scales={scales}"
        print(
            f"{label} acc={accuracy:.4f} cer={float(metrics['cer']):.4f} "
            f"n_correct={metrics['n_correct']} median={statistics.median(collected.latencies):.1f}ms",
            flush=True,
        )
        if accuracy > best[0]:
            best = (accuracy, label)

print(f"BEST {best[1]} acc={best[0]:.4f}")
