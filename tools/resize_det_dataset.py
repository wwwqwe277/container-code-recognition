#!/usr/bin/env python
"""Downscale the YOLO-OBB training images so the dataloader stops being the bottleneck.

The detector is trained at 1024 px; keeping 1920x1080 JPEGs on disk only costs
decode time inside the (single-process) dataloader.  Normalised labels are
resolution independent, so the label files are left untouched.

Usage::

    python tools/resize_det_dataset.py --max-side 1280
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(PROJECT_ROOT / "data/derived/det"))
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--quality", type=int, default=92)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Rewrite every image under ``images/`` so its long side is at most ``max_side``."""
    from PIL import Image

    args = parse_args(argv)
    root = Path(args.root) / "images"
    total = 0
    for path in sorted(root.rglob("*.jpg")):
        with Image.open(path) as handle:
            width, height = handle.size
            longest = max(width, height)
            if longest <= args.max_side:
                continue
            scale = args.max_side / longest
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            resized = handle.convert("RGB").resize(size, Image.LANCZOS)
        resized.save(path, quality=args.quality, optimize=True)
        total += 1
    print(f"resized {total} images to max side {args.max_side}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
