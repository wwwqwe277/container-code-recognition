#!/usr/bin/env python
"""Unified inference entry point required by section 1.4 of the brief.

``predict(image_path)`` returns the list of dictionaries described in section
2.2::

    [{"box": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
      "text": "CSQU3054383",
      "score": 0.97,
      "rejected": False}, ...]

The four corners are ordered top-left, top-right, bottom-right, bottom-left and
are given in the pixel coordinates of the input image.

The module performs no network access and reads no labels; the only global state
is a lazily initialised pipeline so that repeated calls stay fast.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.config import MODEL_DIR  # noqa: E402

_PIPELINE: Any = None


def get_pipeline() -> Any:
    """Return the lazily built singleton pipeline."""
    global _PIPELINE
    if _PIPELINE is None:
        from ccr.pipeline import load_pipeline

        _PIPELINE = load_pipeline(MODEL_DIR)
    return _PIPELINE


def predict(image_path: str) -> list[dict[str, Any]]:
    """Detect and recognise every container number visible in *image_path*."""
    pipeline = get_pipeline()
    return [prediction.as_dict() for prediction in pipeline.predict_image(image_path)]


def main(argv: list[str] | None = None) -> int:
    """CLI helper: run ``predict`` on one or more images and print JSON."""
    parser = argparse.ArgumentParser(description="Container code recognition")
    parser.add_argument("images", nargs="+", help="image paths")
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args(argv)
    payload: dict[str, list[dict[str, Any]]] = {}
    for path in args.images:
        results = predict(path)
        payload[path] = results
        if not args.json:
            print(f"== {path}")
            for item in results:
                flag = " [rejected]" if item["rejected"] else ""
                print(f"   {item['text']}  score={item['score']:.3f}{flag}")
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
