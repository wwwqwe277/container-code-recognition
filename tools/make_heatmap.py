#!/usr/bin/env python
"""Render the per-character heat map figure the brief asks for in section 2.7.

Produces ``reports/figures/character_heatmap.png``: ten validation crops with the
eleven slot boundaries, the predicted character and a bar for the winning class
probability, so a reviewer can see *where* the recogniser is unsure.

Usage::

    python tools/make_heatmap.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.config import DATA, INFERENCE  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default=DATA.val_split)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument(
        "--out", default=str(PROJECT_ROOT / "reports/figures/character_heatmap.png")
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Render the heat map grid."""
    args = parse_args(argv)

    from ccr.dataset import load_split
    from ccr.imageops import load_rgb, rectify
    from ccr.metrics import match_targets
    from ccr.pipeline import load_pipeline
    from ccr.viz import confidence_heatmap

    samples = load_split(args.split, DATA)
    pipeline = load_pipeline(None, None)
    recognizer = pipeline.recognizer
    height, width = recognizer.height, recognizer.width  # type: ignore[attr-defined]

    rows = []
    for sample in samples:
        if len(rows) >= args.count:
            break
        image = load_rgb(sample.path)
        predictions = pipeline.predict_image(sample.path)
        if not predictions:
            continue
        records = match_targets(sample.targets, predictions, INFERENCE.match_iou)
        record = records[0] if records else None
        if record is None:
            continue
        target = sample.targets[record.gt_index]
        crop = rectify(image, predictions[record.pred_index].quad, width, height)
        rows.append((crop, predictions[record.pred_index].slot_probs or [], target.text))

    if not rows:
        print("nothing to draw")
        return 1
    paths = []
    for index, (crop, slot_probs, text) in enumerate(rows):
        path = Path(args.out).with_name(f"heatmap_{index:02d}.png")
        paths.append(confidence_heatmap(crop, slot_probs, text, path))
    # stack the individual figures vertically into one contact sheet
    from PIL import Image

    images = [Image.open(path) for path in paths]
    sheet = Image.new("RGB", (max(im.width for im in images), sum(im.height for im in images)))
    offset = 0
    for im in images:
        sheet.paste(im, (0, offset))
        offset += im.height
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    for path in paths:
        path.unlink(missing_ok=True)
    print(f"wrote {out} ({len(rows)} examples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
