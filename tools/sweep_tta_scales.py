"""Sweep the recogniser scale-TTA configuration on the validation split."""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.config import DATA, INFERENCE
from ccr.dataset import load_split
from ccr.evaluate import _collect
from ccr.metrics import evaluate_split
from ccr.pipeline import load_pipeline

CONFIGS: list[tuple[float, ...]] = [
    (1.0,),
    (0.92, 1.08),
    (0.9, 1.0, 1.1),
]

samples = load_split("val", DATA)
pipeline = load_pipeline(None, None)
for scales in CONFIGS:
    pipeline.config = replace(INFERENCE, tta_scales=scales)
    started = time.perf_counter()
    collected = _collect(pipeline, samples, collect_failures=False)
    elapsed = (time.perf_counter() - started) / len(samples) * 1000.0
    metrics = evaluate_split(
        collected.targets,
        collected.predictions,
        INFERENCE.match_iou,
        image_pairs=collected.image_pairs,
    )
    print(
        f"scales={scales} acc={float(metrics['whole_string_accuracy']):.4f} "
        f"cer={float(metrics['cer']):.4f} ms/img={elapsed:.1f}"
    )
