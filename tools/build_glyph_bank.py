#!/usr/bin/env python
"""Build a bank of *real* character glyphs from the rectified training crops.

The recognition bottleneck is not image quality but the number of distinct
container numbers seen during training: 1095 crops cover only 627 unique strings,
so the model has to generalise to unseen codes from a thin sample.

The fix used here mines the real pixels instead of inventing new ones: because the
rectifier stretches every region to exactly 320x48 and container markings are
monospaced, the eleven characters occupy eleven equal cells.  Slicing those cells
yields roughly twelve thousand labelled glyphs in the true paint, lighting and
blur of the real data.  :mod:`ccr.rec.glyphmix` then recombines them into
arbitrarily many valid container numbers with real appearance.

Usage::

    python tools/build_glyph_bank.py
    # -> data/derived/rec/glyph_bank.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.charset import N_SLOTS, SLOT_VOCABS  # noqa: E402
from ccr.rec.data import load_crops  # noqa: E402

CELLS_PER_SLOT = 60


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", default=str(PROJECT_ROOT / "data/derived/rec/manifest_train.jsonl")
    )
    parser.add_argument("--derived", default=str(PROJECT_ROOT / "data/derived/rec"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data/derived/rec/glyph_bank.npz"))
    parser.add_argument("--min-contrast", type=float, default=3.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Slice every crop into glyph cells and store them per slot/label."""
    args = parse_args(argv)
    images, texts = load_crops(args.manifest, args.derived, apply_rotation=True)
    height, width = images.shape[2], images.shape[3]
    cell_width = width // N_SLOTS
    banks: list[list[list[np.ndarray]]] = [
        [[] for _ in SLOT_VOCABS[slot]] for slot in range(N_SLOTS)
    ]
    kept = 0
    for index in range(len(images)):
        crop = images[index, 0]
        text = texts[index]
        if cell_width * N_SLOTS > width:
            continue
        for slot in range(N_SLOTS):
            left = slot * cell_width
            cell = crop[:, left : left + cell_width]
            if float(cell.std()) < args.min_contrast:
                continue
            label_index = SLOT_VOCABS[slot].index(text[slot])
            if len(banks[slot][label_index]) >= CELLS_PER_SLOT:
                continue
            banks[slot][label_index].append(cell)
            kept += 1
    payload: dict[str, np.ndarray] = {
        "height": np.array([height]),
        "cell_width": np.array([cell_width]),
    }
    for slot in range(N_SLOTS):
        for label_index, cells in enumerate(banks[slot]):
            if not cells:
                continue
            payload[f"s{slot}_c{label_index}"] = np.stack(cells)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    filled = sum(1 for k in payload if k.startswith("s"))
    print(f"kept {kept} glyph cells, {filled} (slot,class) buckets -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
