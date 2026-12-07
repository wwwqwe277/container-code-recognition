"""Bucket the remaining errors by box quality, glyph size and aspect."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "src")

import numpy as np

from ccr.config import DATA, INFERENCE
from ccr.dataset import load_split
from ccr.geometry import quad_aspect
from ccr.metrics import match_targets
from ccr.pipeline import load_pipeline
from ccr.types import Prediction

samples = load_split("val", DATA)
pipeline = load_pipeline(None, None)

rows: list[dict[str, float]] = []
for sample in samples:
    outputs = pipeline.predict_image(sample.path)
    for record in match_targets(sample.targets, outputs, INFERENCE.match_iou):
        quad = outputs[record.pred_index].quad
        sides = [float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4)]
        rows.append(
            {
                "iou": record.iou,
                "short": min(sides),
                "aspect": quad_aspect(quad),
                "correct": 1.0 if record.correct else 0.0,
            }
        )

data = np.array([[r["iou"], r["short"], r["aspect"], r["correct"]] for r in rows])
print(f"matched {len(data)}  accuracy {data[:, 3].mean():.4f}")
for name, column, edges in (
    ("IoU", 0, [0.5, 0.6, 0.7, 0.85, 1.01]),
    ("glyph height px", 1, [0.0, 20.0, 30.0, 45.0, 70.0, 1e9]),
    ("aspect", 2, [0.0, 5.0, 7.0, 10.0, 15.0, 1e9]),
):
    print(f"\n{name}")
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (data[:, column] >= low) & (data[:, column] < high)
        if mask.sum() == 0:
            continue
        print(f"  [{low:>6.2f},{high:>6.2f}) n={int(mask.sum()):3d} acc={data[mask, 3].mean():.3f}")
