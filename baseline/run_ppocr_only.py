"""Run only the zero-shot PP-OCR baseline (CPU) and cache its metrics."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from ccr.config import DATA, INFERENCE
from ccr.dataset import load_split
from ccr.imageops import load_rgb
from ccr.metrics import evaluate_split
from ccr.pipeline import apply_checksum_repair, apply_rejection
from ccr.types import Prediction

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0

samples = load_split(DATA.val_split, DATA)
if LIMIT:
    samples = samples[:LIMIT]
targets = [t for s in samples for t in s.targets]

from rapidocr_onnxruntime import RapidOCR

engine = RapidOCR()
predictions: list[Prediction] = []
started = time.perf_counter()
for sample in samples:
    image = load_rgb(sample.path)
    result, _ = engine(image)
    if not result:
        continue
    for item in result:
        polygon = np.asarray(item[0], dtype=np.float64).reshape(4, 2)
        text = str(item[1]).replace(" ", "").upper()
        score = float(item[2]) if len(item) > 2 else 0.5
        if len(text) != 11 or not text[:4].isalpha() or not text[4:].isdigit():
            continue
        predictions.append(Prediction(quad=polygon, text=text, score=score))
predictions = apply_checksum_repair(predictions, INFERENCE.checksum_repair)
apply_rejection(predictions, INFERENCE.reject_threshold)
metrics = evaluate_split(targets, predictions, INFERENCE.match_iou)
metrics["seconds"] = round(time.perf_counter() - started, 1)
metrics["n_images"] = len(samples)
print(json.dumps(metrics, indent=2))
out = PROJECT_ROOT / "baseline" / "ppocr_result.json"
out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(f"wrote {out}")
