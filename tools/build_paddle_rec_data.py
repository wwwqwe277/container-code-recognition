"""Build the PaddleOCR recognition dataset from our own manifests.

PaddleOCR's simple dataset expects one ``relative/path.png<TAB>label`` line per
crop plus a character dictionary that starts with a blank token.  This script
converts our manifests into that layout so the official trainer can consume them
without touching the crop images themselves.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = PROJECT_ROOT / "data/derived/rec"


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "_paddle_data"))
    return parser.parse_args()


def main() -> int:
    """Write train.txt, val.txt and the character dictionary."""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    (out / "ppocr_keys.txt").write_text(
        "blank\n" + "\n".join(alphabet) + "\n", encoding="utf-8"
    )

    def rows(manifest: Path, drop_unknown_rotation: bool) -> list[str]:
        lines: list[str] = []
        for line in manifest.open(encoding="utf-8"):
            row = json.loads(line)
            if drop_unknown_rotation and int(row.get("rotation", 0) or 0) < 0:
                continue
            absolute = (BASE / row["crop"]).resolve()
            if not absolute.exists():
                continue
            lines.append(f"{absolute.as_posix()}\t{row['text']}")
        return lines

    train = rows(BASE / "manifest_train_aug.jsonl", True)
    val = rows(BASE / "manifest_val_det.jsonl", False)
    (out / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    print(f"train {len(train)} rows, val {len(val)} rows, alphabet {len(alphabet)} chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
