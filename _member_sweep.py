"""Try several ensemble member subsets under the best inference settings."""

from __future__ import annotations

import json
import shutil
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

ROOT = Path("D:/game/container-code-recognition")
VARIANTS = ROOT / "data/derived/model_variants"
SOURCES = {
    "a": ROOT / "models/recognizer_pt.pt",
    "b": ROOT / "models/recognizer_pt_s7.pt",
    "c": ROOT / "models/recognizer_pt_s13.pt",
    "d": ROOT / "models/recognizer_pt_s21.pt",
    "e": ROOT / "models/recognizer_pt_s42.pt",
}
SUBSETS = [("a", "b", "c"), ("a", "b", "e"), ("a", "c", "e"), ("b", "c", "e"),
           ("a", "b", "c", "e"), ("a", "b", "c", "d", "e")]

samples = load_split("val", DATA)
for subset in SUBSETS:
    directory = VARIANTS / ("sub_" + "".join(subset))
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "models/detector.pt", directory / "detector.pt")
    names = []
    for index, key in enumerate(subset):
        name = f"member{index}.pt"
        shutil.copy(SOURCES[key], directory / name)
        names.append(name)
    (directory / "recognizer_ensemble.json").write_text(
        json.dumps({"checkpoints": names}), encoding="utf-8"
    )
    pipeline = load_pipeline(str(directory), None)
    pipeline.config = replace(
        INFERENCE, box_scale=1.04, tta_scales=(0.95, 1.05), reject_threshold=0.15
    )
    collected = _collect(pipeline, samples, collect_failures=False)
    metrics = evaluate_split(
        collected.targets, collected.predictions, INFERENCE.match_iou, image_pairs=collected.image_pairs
    )
    print(
        f"{''.join(subset)} acc={float(metrics['whole_string_accuracy']):.4f} "
        f"cer={float(metrics['cer']):.4f} n={metrics['n_correct']} "
        f"median={statistics.median(collected.latencies):.1f}ms",
        flush=True,
    )
