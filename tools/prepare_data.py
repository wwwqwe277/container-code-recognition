#!/usr/bin/env python
"""Build every derived dataset from the raw course data.

Usage::

    python tools/prepare_data.py                    # detector labels + crops
    python tools/prepare_data.py --resolve-rotation  # additionally fix crop
                                                     # orientation with an OCR
                                                     # oracle (train split only)

Outputs (all under ``data/derived``)::

    det/{images,labels}/{train,val}   YOLO-OBB layout
    det/data.yaml                     Ultralytics dataset descriptor
    rec/crops/{train,val}/*.png       rectified ground-truth crops
    rec/manifest_{train,val}.jsonl    crop -> string + rotation manifest
    reports/data_audit.json           split audit proving no leakage
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ccr.config import DATA, RECOGNIZER, DataConfig  # noqa: E402
from ccr.dataset import (  # noqa: E402
    build_recognition_manifest,
    describe,
    leakage_report,
    load_all,
    read_manifest,
    write_manifest,
    write_yolo_data_yaml,
    write_yolo_obb_dataset,
)
from ccr.metrics import edit_distance  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None, help="directory with train/ and val/")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "derived"))
    parser.add_argument("--resolve-rotation", action="store_true")
    parser.add_argument(
        "--no-oracle",
        action="store_true",
        help="mark every crop rotation=-1 and let the recogniser resolve it",
    )
    parser.add_argument(
        "--only-rotation",
        action="store_true",
        help="skip the dataset rebuild and only refresh the crop orientations",
    )
    parser.add_argument("--report-dir", default=str(PROJECT_ROOT / "reports"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the preparation pipeline."""
    args = parse_args(argv)
    config: DataConfig = DataConfig(root=Path(args.data_root)) if args.data_root else DATA
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.only_rotation:
        manifest_path = out_dir / "rec" / f"manifest_{config.train_split}.jsonl"
        rows = read_manifest(manifest_path)
        print(f"refreshing orientations for {len(rows)} crops in {manifest_path.name}")
        rows = resolve_rotations(rows, out_dir / "rec")
        write_manifest(rows, manifest_path)
        print(f"wrote {manifest_path}")
        return 0

    splits = load_all(config)
    print(f"loaded splits: {sorted(splits)}")
    for split, samples in splits.items():
        stats = describe(samples)
        print(f"  {split}: {json.dumps(stats.as_dict())}")

    audit = leakage_report(splits)
    audit_path = Path(args.report_dir) / "data_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"data audit -> {audit_path}  (leakage={audit['has_leakage']})")

    det_dir = out_dir / "det"
    for split, samples in splits.items():
        summary = write_yolo_obb_dataset(samples, det_dir, split)
        print(f"detector dataset {split}: {summary['n_images']} images, {summary['n_boxes']} boxes")
    data_yaml = write_yolo_data_yaml(det_dir)
    print(f"ultralytics descriptor -> {data_yaml}")

    for split, samples in splits.items():
        rows = build_recognition_manifest(
            samples, split, out_dir / "rec", RECOGNIZER.height, RECOGNIZER.width
        )
        manifest_path = out_dir / "rec" / f"manifest_{split}.jsonl"
        if args.no_oracle:
            for row in rows:
                row["rotation"] = -1
            print(f"recognition manifest {split}: {len(rows)} crops, orientation deferred")
        elif args.resolve_rotation and split == config.train_split:
            rows = resolve_rotations(rows, out_dir / "rec")
        write_manifest(rows, manifest_path)
        print(f"recognition manifest {split}: {len(rows)} crops -> {manifest_path}")
    return 0


def resolve_rotations(
    rows: list[dict[str, object]],
    rec_dir: Path,
    scales: tuple[int, ...] = (320,),
) -> list[dict[str, object]]:
    """Decide, per crop, which rotation makes the text upright.

    A general-purpose OCR is used purely as a *label bootstrapping* aid while
    building the training set: the ground-truth string is known, so the correct
    orientation is simply the one whose transcription is closest to it.  A single
    normalised probe height is used because the rectangular probe is stretched to
    a fixed width, which keeps the OCR cost linear in the number of crops.

    Rows the oracle cannot decide are marked with ``rotation = -1`` and resolved
    afterwards by :mod:`tools.bootstrap_rotation`, which uses the recogniser's
    own confidence.  Neither training nor evaluation depends on the OCR at run
    time.
    """
    import cv2

    engine = _load_oracle()
    image_cache: dict[str, np.ndarray] = {}
    resolved = unknown = 0
    started = time.time()
    for position, row in enumerate(rows):
        name = str(row["image_id"])
        if name not in image_cache:
            if len(image_cache) > 2:
                image_cache.pop(next(iter(image_cache)))
            image_cache[name] = _load_source_image(row)
        image = image_cache[name]
        quad = np.asarray(row["source_quad"], dtype=np.float64)
        best: dict[int, int] = {}
        for turns in (0, 2):
            distance = 10**6
            for height in scales:
                probe = _warp_for_oracle(image, quad, height)
                probe = np.ascontiguousarray(np.rot90(probe, k=turns))
                text = _read_with_oracle(engine, probe)
                if text:
                    distance = min(distance, edit_distance(text, str(row["text"])))
            best[turns] = distance
        if best[0] == best[2]:
            row["rotation"] = -1
            unknown += 1
        else:
            row["rotation"] = 0 if best[0] < best[2] else 2
            resolved += 1
        if (position + 1) % 100 == 0:
            elapsed = time.time() - started
            print(
                f"  {position + 1}/{len(rows)} crops  decided={resolved} unknown={unknown} "
                f"{elapsed:.0f}s",
                flush=True,
            )
    del cv2
    print(
        f"rotation resolution: {resolved}/{len(rows)} decided by OCR, "
        f"{unknown} deferred to self-training"
    )
    return rows


def _load_source_image(row: dict[str, object]) -> np.ndarray:
    """Load the original image a manifest row was cropped from."""
    from ccr.config import DATA
    from ccr.imageops import load_rgb

    split = str(row["crop"]).split("/")[1]
    return load_rgb(DATA.images(split) / str(row["image_id"]))


def _warp_for_oracle(image: np.ndarray, quad: np.ndarray, width: int = 320) -> np.ndarray:
    """Warp the region to a fixed width at its natural aspect ratio.

    A fixed *width* is used rather than a fixed height because the OCR recogniser
    rescales its input to a canonical width; keeping the probe narrow avoids the
    pathological cost of very wide inputs for long thin regions.
    """
    import cv2

    from ccr.geometry import order_quad, quad_aspect

    points = order_quad(quad)
    aspect = quad_aspect(points)
    height = int(np.clip(round(width / aspect), 16, 96))
    matrix = cv2.getPerspectiveTransform(
        points.astype(np.float32),
        np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        ),
    )
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC)


def _load_oracle() -> object:
    """Import the OCR oracle lazily so the module works without it installed."""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "rapidocr-onnxruntime is required for --resolve-rotation; "
            "install it with: pip install -r requirements-tools.txt"
        ) from exc
    return RapidOCR()


def _read_with_oracle(engine: object, image: np.ndarray, limit: int = 40) -> str:
    """Return the transcription of one rectified probe using the recogniser only.

    Detection and the angle classifier are disabled: the probe is already a
    single text line, so running the detector would only add cost.
    """
    import cv2

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    result, _ = engine(bgr, use_det=False, use_cls=False, use_rec=True)  # type: ignore[operator]
    if not result:
        return ""
    pieces: list[str] = []
    for item in result[:limit]:
        pieces.append(str(item[0]))
    return "".join(pieces).replace(" ", "").upper()


if __name__ == "__main__":
    raise SystemExit(main())
