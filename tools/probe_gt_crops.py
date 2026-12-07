#!/usr/bin/env python
"""Measure recognition accuracy on the validation split's ground-truth crops.

This isolates the recogniser from detection: the crops come from the annotated
quads, so the number is the ceiling the end-to-end metric can reach apart from
detection recall.  It is also the fastest way to A/B two recogniser variants
(seconds instead of the minutes a full pipeline pass costs).

Usage::

    python tools/probe_gt_crops.py models/recognizer.pt models/recognizer_s7.pt
    python tools/probe_gt_crops.py --split train models/recognizer.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.rec.data import load_crops  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", help="recogniser checkpoints")
    parser.add_argument("--split", default="val")
    parser.add_argument("--derived", default=str(PROJECT_ROOT / "data/derived/rec"))
    parser.add_argument("--ensemble", action="store_true", help="average all checkpoints")
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Print the accuracy of each checkpoint (and of their ensemble)."""
    args = parse_args(argv)
    from ccr.config import resolve_device
    from ccr.rec.ensemble import EnsembleRunner
    from ccr.rec.infer import SlotRecognizerRunner

    base = Path(args.derived)
    images, texts = load_crops(base / f"manifest_{args.split}.jsonl", base, apply_rotation=False)
    runtime = resolve_device(args.device)

    def score(runner: object) -> tuple[float, float]:
        upright = correct = 0
        for index in range(len(images)):
            crop = images[index, 0]
            first = runner.recognize(crop)  # type: ignore[attr-defined]
            second = runner.recognize(np.rot90(crop, 2))  # type: ignore[attr-defined]
            chosen = second.text if second.score > first.score else first.text
            upright += int(first.text == texts[index])
            correct += int(chosen == texts[index])
        total = len(images)
        return correct / total, upright / total

    for checkpoint in args.checkpoints:
        runner = SlotRecognizerRunner(Path(checkpoint), runtime)
        tta, upright = score(runner)
        print(f"{Path(checkpoint).name:<28} tta={tta:.4f} upright={upright:.4f}")

    if args.ensemble and len(args.checkpoints) > 1:
        runner = EnsembleRunner([Path(c) for c in args.checkpoints], runtime)
        tta, upright = score(runner)
        print(f"{'ENSEMBLE':<28} tta={tta:.4f} upright={upright:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
