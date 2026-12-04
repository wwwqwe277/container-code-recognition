#!/usr/bin/env python
"""Evaluate the two baselines on the validation split.

Usage::

    python baseline/run_baselines.py --split val

Writes ``baseline/results.json`` with the full metric block for each baseline so
that ``reports/ablation.md`` can quote a like-for-like comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "baseline"))

from ccr.config import DATA, INFERENCE, MODEL_DIR, resolve_device  # noqa: E402
from ccr.dataset import load_split  # noqa: E402
from ccr.metrics import evaluate_split  # noqa: E402
from ccr.types import ImageSample, Prediction, Target  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default=DATA.val_split)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "baseline" / "results.json"))
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument(
        "--skip-ppocr", action="store_true", help="reuse the cached zero-shot result"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run both baselines and write the comparison file."""
    args = parse_args(argv)
    samples = load_split(args.split, DATA)
    if args.max_images:
        samples = samples[: args.max_images]
    targets = [target for sample in samples for target in sample.targets]
    print(f"baseline evaluation on {len(samples)} images / {len(targets)} targets")

    results: dict[str, object] = {}
    results["classical"] = run_classical(samples, targets, resolve_device(args.device))
    if args.skip_ppocr:
        cached = PROJECT_ROOT / "baseline" / "ppocr_result.json"
        results["ppocr_zero_shot"] = (
            json.loads(cached.read_text(encoding="utf-8"))
            if cached.exists()
            else {"error": "no cached zero-shot result"}
        )
    else:
        results["ppocr_zero_shot"] = run_ppocr(samples, targets)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


def run_classical(
    samples: list[ImageSample],
    targets: list[Target],
    device: str,
) -> dict[str, object]:
    """Detector from the main pipeline + nearest-neighbour glyph classifier."""
    from classical import ClassicalRecognizer, GlyphTemplateBank

    from ccr.det.yolo_obb import YoloObbDetector
    from ccr.pipeline import ContainerCodePipeline
    from ccr.rec.data import load_crops

    bank = GlyphTemplateBank()
    images, texts = load_crops(
        PROJECT_ROOT / "data/derived/rec/manifest_train.jsonl",
        PROJECT_ROOT / "data/derived/rec",
    )
    for crop, text in zip(images, texts, strict=True):
        bank.add(crop[0], text)
    print(f"classical baseline: {bank.n_templates()} glyph templates")

    detector = YoloObbDetector(MODEL_DIR / "detector.pt", device=device)
    recognizer = ClassicalRecognizer(bank)
    pipeline = ContainerCodePipeline(detector, recognizer, INFERENCE, device)  # type: ignore[arg-type]
    predictions: list[Prediction] = []
    started = time.perf_counter()
    for sample in samples:
        predictions.extend(pipeline.predict_image(sample.path))
    metrics = evaluate_split(targets, predictions, INFERENCE.match_iou)
    metrics["seconds"] = round(time.perf_counter() - started, 1)
    return metrics


def run_ppocr(
    samples: list[ImageSample],
    targets: list[Target],
) -> dict[str, object]:
    """Zero-shot PP-OCR end-to-end, with the same ISO post-processing."""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return {"error": "rapidocr-onnxruntime not installed (see requirements-tools.txt)"}

    from ccr.imageops import load_rgb
    from ccr.iso6346 import repair
    from ccr.pipeline import apply_checksum_repair, apply_rejection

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
    del repair
    predictions = apply_checksum_repair(predictions, INFERENCE.checksum_repair)
    apply_rejection(predictions, INFERENCE.reject_threshold)
    metrics = evaluate_split(targets, predictions, INFERENCE.match_iou)
    metrics["seconds"] = round(time.perf_counter() - started, 1)
    return metrics


if __name__ == "__main__":
    raise SystemExit(main())
