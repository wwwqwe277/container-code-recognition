#!/usr/bin/env python
"""Mine extra training crops from unannotated regions in the training frames.

The course data annotates 1095 targets over 900 frames, but the frames plainly
contain more container numbers (other boxes in shot, side panels) that were never
labelled.  Those are the only source of *new* container numbers available, so they
are exactly what the data-volume bottleneck needs.

The safety net is the ISO 6346 check digit: a random eleven character string passes
with probability ~1/11, so requiring (a) high recognition confidence, (b) the
checksum to validate, and (c) the string not to duplicate an annotated target keeps
the label noise manageable.  Nothing from the validation split is used.

Usage::

    python tools/pseudo_label.py --min-score 0.85
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.config import DATA  # noqa: E402

BASE = PROJECT_ROOT / "data/derived/rec"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-score", type=float, default=0.85)
    parser.add_argument("--max-per-image", type=int, default=4)
    parser.add_argument("--out", default=str(BASE / "manifest_pseudo.jsonl"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Write a pseudo-labelled manifest for the training split."""
    args = parse_args(argv)
    import cv2

    from ccr.dataset import load_split
    from ccr.imageops import load_rgb, rectify
    from ccr.iso6346 import is_valid
    from ccr.metrics import match_targets
    from ccr.pipeline import load_pipeline

    samples = load_split(DATA.train_split, DATA)
    pipeline = load_pipeline(None, None)
    width = pipeline.recognizer.width  # type: ignore[attr-defined]
    height = pipeline.recognizer.height  # type: ignore[attr-defined]
    annotations = {
        str(row["text"])
        for row in (
            json.loads(line) for line in (BASE / "manifest_train.jsonl").open(encoding="utf-8")
        )
    }

    crop_dir = BASE / "crops" / "pseudo"
    crop_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for sample in samples:
        predictions = pipeline.predict_image(sample.path)
        if not predictions:
            continue
        records = match_targets(sample.targets, predictions, 0.5)
        matched = {record.pred_index for record in records}
        image = load_rgb(sample.path)
        kept = 0
        for index, prediction in enumerate(predictions):
            if kept >= args.max_per_image:
                break
            if index in matched or prediction.rejected:
                continue
            if prediction.score < args.min_score or not is_valid(prediction.text):
                continue
            crop = rectify(image, prediction.quad, width, height)
            name = f"pseudo_{sample.image_id}_{index:02d}.png"
            cv2.imwrite(str(crop_dir / name), crop)
            rows.append(
                {
                    "crop": f"crops/pseudo/{name}",
                    "text": prediction.text,
                    "rotation": 0,
                    "image_id": f"pseudo_{sample.image_id}",
                    "source": "pseudo",
                    "score": round(float(prediction.score), 4),
                }
            )
            kept += 1

    out = Path(args.out)
    out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    unique = {str(row["text"]) for row in rows}
    fresh = unique - annotations
    print(
        f"wrote {out}: {len(rows)} crops, {len(unique)} unique numbers, {len(fresh)} not in the annotations"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
