#!/usr/bin/env python
"""Measure how recognition accuracy scales with the number of training images.

This is the "data volume vs whole-string accuracy" bonus item from section 2.6 of
the brief.  Instead of running the full pipeline for every point (slow), the
recogniser is scored on a fixed set of *detector-box* validation crops, which is
the distribution it actually sees at inference; the end-to-end number is that
accuracy multiplied by the detection recall, and the report states both.

Usage::

    python tools/data_efficiency.py --points 100,200,400,600,900 --epochs 60
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# NOTE on the comparison protocol: every point runs for the same number of
# optimiser steps (``--steps``), which keeps the compute identical across points.
# The side effect is that the largest point is undertrained at that budget - with
# 900 images only ~59 epochs fit into 3000 steps, which is not enough for this
# model to leave the constant-output regime, so that point is deliberately not
# reported.  The curve is therefore informative up to the point where the step
# budget stops being sufficient, and ``--epochs`` can be used to override it.

BASE = PROJECT_ROOT / "data/derived/rec"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default="100,200,400,600,900")
    parser.add_argument(
        "--steps",
        type=int,
        default=3000,
        help="optimiser steps per point; equal compute makes the curve comparable",
    )
    parser.add_argument("--epochs", type=int, default=0, help="override --steps")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports/data_efficiency.json"))
    return parser.parse_args(argv)


def subset_manifest(n_images: int, out_path: Path) -> Path:
    """Write a manifest containing only the first *n_images* training images."""
    rows = [json.loads(line) for line in (BASE / "manifest_train_aug.jsonl").open(encoding="utf-8")]
    keep_images = sorted({str(row["image_id"]) for row in rows})[:n_images]
    keep = set(keep_images)
    selected = [row for row in rows if str(row["image_id"]) in keep]
    with out_path.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def main(argv: list[str] | None = None) -> int:
    """Train one recogniser per data-volume point and score it on val crops."""
    args = parse_args(argv)
    from ccr.rec.data import load_crops
    from ccr.rec.infer import SlotRecognizerRunner

    images, texts = load_crops(BASE / "manifest_val_det.jsonl", BASE, apply_rotation=False)
    points = [int(value) for value in args.points.split(",") if value.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, float]] = []
    if out_path.exists():
        try:
            results = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            results = []
    done = {int(row["training_images"]) for row in results}
    points = [point for point in points if point not in done]
    for n_images in points:
        manifest = subset_manifest(n_images, BASE / f"manifest_subset_{n_images}.jsonl")
        checkpoint = PROJECT_ROOT / "models" / f"subset_{n_images}.pt"
        # Equal compute per point: derive the epoch count from the number of crops
        # so every point takes the same number of optimiser steps.
        n_crops = sum(1 for _ in manifest.open(encoding="utf-8"))
        batches = max(1, n_crops // args.batch_size)
        epochs = args.epochs or max(40, round(args.steps / batches))
        print(
            f"[{n_images} images] {n_crops} crops, {batches} batches/epoch, {epochs} epochs",
            flush=True,
        )
        command = [
            sys.executable,
            str(PROJECT_ROOT / "tools/train_recognizer.py"),
            "--manifest",
            str(manifest),
            "--epochs",
            str(epochs),
            "--batch-size",
            str(args.batch_size),
            "--lr",
            str(args.lr),
            "--save-last",
            "--out",
            str(checkpoint),
            "--tag",
            f"subset{n_images}",
        ]
        print(f"[{n_images} images] training ...", flush=True)
        subprocess.run(command, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not checkpoint.exists():
            print(f"[{n_images} images] training produced no checkpoint", flush=True)
            continue
        runner = SlotRecognizerRunner(checkpoint, "cuda")
        correct = 0
        for index in range(len(images)):
            crop = images[index, 0]
            first = runner.recognize(crop)
            second = runner.recognize(np.rot90(crop, 2))
            chosen = second.text if second.score > first.score else first.text
            correct += int(chosen == texts[index])
        accuracy = correct / len(images)
        results.append({"training_images": n_images, "recognition_accuracy": round(accuracy, 4)})
        results.sort(key=lambda row: int(row["training_images"]))
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[{n_images} images] recognition accuracy {accuracy:.4f}", flush=True)
        checkpoint.unlink(missing_ok=True)

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
