#!/usr/bin/env python
"""Fine-tune the YOLO-OBB text-region detector.

Usage::

    python tools/train_detector.py --epochs 120 --imgsz 1024 --device cuda
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.config import DETECTOR, MODEL_DIR, DetectorConfig  # noqa: E402
from ccr.det.yolo_obb import evaluate_detector, train_detector  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data/derived/det/data.yaml"))
    parser.add_argument("--epochs", type=int, default=DETECTOR.epochs)
    parser.add_argument("--imgsz", type=int, default=DETECTOR.image_size)
    parser.add_argument("--batch", type=int, default=DETECTOR.batch_size)
    parser.add_argument("--device", default=None)
    parser.add_argument("--weights", default=DETECTOR.weights)
    parser.add_argument("--name", default=DETECTOR.name)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="dataloader worker processes; 0 avoids the Windows shared-memory IPC path",
    )
    parser.add_argument("--out", default=str(MODEL_DIR / "detector.pt"))
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Train the detector and copy the best checkpoint into ``models/``."""
    args = parse_args(argv)
    config = DetectorConfig(
        weights=args.weights,
        image_size=args.imgsz,
        epochs=args.epochs,
        batch_size=args.batch,
        name=args.name,
    )
    best = train_detector(
        data_yaml=args.data,
        config=config,
        project_dir=PROJECT_ROOT / "runs",
        device=args.device,
        overrides={"workers": args.workers, "plots": False},
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out_path)
    print(f"copied best checkpoint -> {out_path}")
    if not args.skip_eval:
        metrics = evaluate_detector(out_path, args.data, args.device, args.imgsz)
        print(json.dumps(metrics, indent=2))
        (out_path.parent / "detector_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
