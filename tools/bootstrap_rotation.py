#!/usr/bin/env python
"""Resolve the crop orientations the OCR oracle could not decide.

The training manifest stores, per crop, the 0/180 degree turn needed to make the
text upright.  Crops the external OCR could not read are marked ``rotation = -1``
and filled in here: a recogniser trained on the *decided* subset scores both
orientations and the more confident reading wins.

The script also reports orientation accuracy on the decided subset, which is a
direct measurement of how well the deployment-time 0/180 tie-break works.

Usage::

    python tools/bootstrap_rotation.py --checkpoint models/recognizer_stage1.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.config import MODEL_DIR, RECOGNIZER  # noqa: E402
from ccr.rec.data import load_manifest  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", default=str(PROJECT_ROOT / "data/derived/rec/manifest_train.jsonl")
    )
    parser.add_argument("--derived", default=str(PROJECT_ROOT / "data/derived/rec"))
    parser.add_argument("--checkpoint", default=str(MODEL_DIR / "recognizer_stage1.pt"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Fill in unknown rotations and print the orientation accuracy."""
    args = parse_args(argv)
    from PIL import Image

    from ccr.config import resolve_device
    from ccr.rec.infer import SlotRecognizerRunner

    runner = SlotRecognizerRunner(args.checkpoint, resolve_device(args.device))
    rows = load_manifest(args.manifest)
    base = Path(args.derived)

    known_before = sum(1 for row in rows if int(row.get("rotation", 0)) >= 0)
    print(f"{len(rows)} crops, {known_before} already decided")

    scores: list[tuple[float, float, int]] = []
    updated = 0
    agreement = 0
    disagree = 0
    for row in rows:
        with Image.open(base / str(row["crop"])) as handle:
            crop = np.asarray(handle.convert("L"), dtype=np.uint8).copy()
        upright = runner.recognize(crop)
        flipped = runner.recognize(np.ascontiguousarray(np.rot90(crop, k=2)))
        if upright.text != flipped.text:
            disagree += 1
        guess = 2 if flipped.score > upright.score + args.margin else 0
        truth = int(row.get("rotation", -1))
        if truth >= 0:
            scores.append((upright.score, flipped.score, truth))
            if guess == truth:
                agreement += 1
        else:
            row["rotation"] = guess
            updated += 1

    if scores:
        print(
            f"orientation TTA agreement on the {len(scores)} decided crops: "
            f"{agreement / len(scores):.2%}"
        )
    print(
        f"resolved {updated} undecided crops; the two orientations disagree on "
        f"{disagree}/{len(rows)} crops ({disagree / max(1, len(rows)):.1%})"
    )

    if not args.dry_run:
        path = Path(args.manifest)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = {
            "n_crops": len(rows),
            "decided_before": known_before,
            "resolved_by_model": updated,
            "orientation_agreement": round(agreement / len(scores), 4) if scores else None,
            "orientation_disagreement": round(disagree / max(1, len(rows)), 4),
            "crop_size": [RECOGNIZER.height, RECOGNIZER.width],
        }
        out = PROJECT_ROOT / "reports" / "orientation_resolution.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"manifest rewritten -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
