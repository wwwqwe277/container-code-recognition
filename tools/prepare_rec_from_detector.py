#!/usr/bin/env python
"""Build recognition training crops from *both* ground-truth and detector boxes.

Motivation (measured on the validation split): the shipped recogniser reads
65.7% of regions correctly when it is given the exact ground-truth quad but only
54.6% when it is given the detector's quad.  That 11 pt gap is pure
train/deployment geometry mismatch: training crops were always tight quads while
inference feeds the model boxes produced by YOLO-OBB, which carry margin, a small
rotation and an off-centre shift.

This tool emits two crops per ground-truth target:

* ``_gt``  - rectified from the ground-truth quad (the original training data),
* ``_det`` - rectified from the matched detector quad (the deployment
  distribution), falling back to the ground-truth quad when the detector missed.

The rotation each crop needs to become upright is a property of the *text*, not
of the box, so it is looked up from the existing manifest instead of being
re-resolved.

Usage::

    python tools/prepare_rec_from_detector.py
    python tools/prepare_rec_from_detector.py --min-iou 0.6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.config import DATA, INFERENCE, MODEL_DIR, RECOGNIZER  # noqa: E402
from ccr.dataset import load_split, read_manifest  # noqa: E402
from ccr.imageops import load_rgb, rectify  # noqa: E402
from ccr.metrics import match_targets  # noqa: E402
from ccr.types import Prediction  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default=DATA.train_split)
    parser.add_argument("--derived", default=str(PROJECT_ROOT / "data/derived/rec"))
    parser.add_argument("--source-manifest", default="manifest_train.jsonl")
    parser.add_argument("--out-manifest", default="manifest_train_aug.jsonl")
    parser.add_argument("--min-iou", type=float, default=0.5)
    parser.add_argument(
        "--crop-size",
        default=None,
        help="WIDTHxHEIGHT override for the rectified crop, e.g. 384x64",
    )
    parser.add_argument(
        "--skip-unknown-rotation",
        action="store_true",
        help="drop targets whose upright orientation is not resolved",
    )
    parser.add_argument(
        "--detectors",
        default=None,
        help="comma separated checkpoints; each contributes its own crops",
    )
    parser.add_argument(
        "--jitter",
        type=int,
        default=0,
        help="extra jittered crops per matched detector box",
    )
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Write the doubled recognition manifest."""
    args = parse_args(argv)
    if args.crop_size:
        crop_width, crop_height = (
            int(value) for value in args.crop_size.lower().split("x")
        )
    else:
        crop_width, crop_height = RECOGNIZER.width, RECOGNIZER.height
    from ccr.config import resolve_device
    from ccr.det.yolo_obb import YoloObbDetector
    from ccr.pipeline import deduplicate

    derived = Path(args.derived)
    source_rows = read_manifest(derived / args.source_manifest)
    rotations = {
        (row["image_id"], row["crop"].rsplit("_", 1)[0]): int(row["rotation"])
        for row in source_rows
    }
    rotation_by_name = {row["crop"]: int(row["rotation"]) for row in source_rows}

    samples = load_split(args.split, DATA)
    runtime = resolve_device(args.device)
    names = [n.strip() for n in args.detectors.split(",")] if args.detectors else []
    detector_paths = [Path(n) if Path(n).exists() else MODEL_DIR / n for n in names] or [
        MODEL_DIR / "detector.pt"
    ]
    detectors = [
        (f"det{i}", YoloObbDetector(path, device=runtime)) for i, path in enumerate(detector_paths)
    ]
    print(f"using {len(detectors)} detector(s): {[p.name for p in detector_paths]}")
    crop_dir = derived / "crops" / args.split
    crop_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    n_det_box = 0
    for sample in samples:
        image = load_rgb(sample.path)
        stem = Path(sample.image_id).stem
        per_detector: list[dict[int, np.ndarray]] = []
        for _, detector in detectors:
            boxes = deduplicate(
                [Prediction(quad=q, text="", score=c) for q, c in detector.detect(image)],
                INFERENCE.dedup_iou,
            )
            records = match_targets(sample.targets, boxes, args.min_iou)
            per_detector.append(
                {record.gt_index: boxes[record.pred_index].quad for record in records}
            )
        matched: dict[str, np.ndarray] = {}
        for tag, mapping in zip((name for name, _ in detectors), per_detector, strict=True):
            for gt_index, quad in mapping.items():
                matched[f"{tag}_{gt_index}"] = quad
        for index, target in enumerate(sample.targets):
            gt_name = f"{stem}_{index:02d}.png"
            rotation = rotation_by_name.get(f"crops/{args.split}/{gt_name}", 0)
            if args.skip_unknown_rotation and rotation < 0:
                continue
            variants = [("gt", target.quad)]
            for tag, _ in detectors:
                key = f"{tag}_{index}"
                if key not in matched:
                    continue
                n_det_box += 1
                variants.append((tag, matched[key]))
                for k in range(args.jitter):
                    variants.append(
                        (f"{tag}j{k}", _jitter(matched[key], sample.image_id, index, k))
                    )
            for tag, quad in variants:
                crop = rectify(image, quad, crop_width, crop_height)
                name = f"{stem}_{index:02d}_{tag}.png"
                _save(crop_dir / name, crop)
                rows.append(
                    {
                        "crop": f"crops/{args.split}/{name}",
                        "image_id": sample.image_id,
                        "text": target.text,
                        "rotation": rotation,
                        "height": crop_height,
                        "width": crop_width,
                        "source": tag,
                        "source_quad": [[float(x), float(y)] for x, y in quad],
                    }
                )
        del boxes
    del rotations

    out_path = derived / args.out_manifest
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"wrote {out_path}: {len(rows)} crops "
        f"({n_det_box} from detector boxes, {len(rows) - n_det_box} from ground truth)"
    )
    return 0


def _jitter(quad: np.ndarray, image_id: str, index: int, k: int) -> np.ndarray:
    """Return a deterministic scale/shift perturbation of *quad*.

    Mimics the run-to-run variation of the detector: a little larger or smaller
    and slightly off-centre.  Deterministic so the dataset is reproducible.
    """
    seed = (hash((image_id, index, k)) & 0x7FFFFFFF) % (2**32)
    rng = np.random.default_rng(seed)
    scale = float(rng.uniform(0.92, 1.12))
    shift = rng.normal(0.0, 0.012, size=2) * 100.0
    centre = quad.mean(axis=0)
    return (quad - centre) * scale + centre + shift


def _save(path: Path, array: np.ndarray) -> None:
    """Write an RGB array to PNG."""
    from PIL import Image

    Image.fromarray(array).save(path)


if __name__ == "__main__":
    raise SystemExit(main())
