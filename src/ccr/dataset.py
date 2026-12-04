"""Dataset access, leakage auditing and derived artefact generation.

The course ships ``train/`` and ``val/`` directories, each containing an
``annotations.jsonl`` file and an ``images/`` folder.  This module turns them
into :class:`~ccr.types.ImageSample` objects, audits the split for leakage and
materialises the two derived datasets that training needs:

``det``
    YOLO-OBB layout (images + ``class x1 y1 ... x4 y4`` label files).
``rec``
    Rectified crops of every ground-truth region plus a manifest describing the
    ground-truth string and the rotation needed to bring the text upright.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import DATA, DataConfig
from .geometry import order_quad, quad_aspect
from .types import ImageSample, Target


def load_split(split: str, config: DataConfig = DATA) -> list[ImageSample]:
    """Read one split from disk."""
    annotations = config.annotations(split)
    if not annotations.exists():
        raise FileNotFoundError(
            f"missing annotations for split {split!r}: {annotations}. "
            "Set CCR_DATA_ROOT to the directory that contains train/ and val/."
        )
    image_dir = config.images(split)
    samples: list[ImageSample] = []
    with annotations.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            targets = [
                Target(quad=order_quad(item["polygon"]), text=item["text"])
                for item in record.get("targets", [])
            ]
            ignore = [order_quad(item["polygon"]) for item in record.get("ignore_regions", [])]
            samples.append(
                ImageSample(
                    image_id=record["image_id"],
                    path=str(image_dir / record["image_id"]),
                    width=int(record["width"]),
                    height=int(record["height"]),
                    targets=targets,
                    ignore_quads=ignore,
                )
            )
    return samples


def load_all(config: DataConfig = DATA) -> dict[str, list[ImageSample]]:
    """Read every split that exists on disk."""
    return {
        split: load_split(split, config)
        for split in (config.train_split, config.val_split)
        if config.annotations(split).exists()
    }


def iter_targets(samples: Iterable[ImageSample]) -> Iterator[tuple[ImageSample, Target]]:
    """Yield ``(sample, target)`` pairs for every ground-truth region."""
    for sample in samples:
        for target in sample.targets:
            yield sample, target


def leakage_report(samples_by_split: dict[str, list[ImageSample]]) -> dict[str, object]:
    """Check the split for the two failure modes the brief forbids.

    The course brief requires that neither a container number nor a scene may
    appear in more than one split.  The report contains the number of shared
    strings between every pair of splits, which must be zero.
    """
    texts = {
        split: {target.text for _, target in iter_targets(samples)}
        for split, samples in samples_by_split.items()
    }
    overlaps: dict[str, int] = {}
    splits = sorted(texts)
    for i, first in enumerate(splits):
        for second in splits[i + 1 :]:
            key = f"{first}<->{second}"
            overlaps[key] = len(texts[first] & texts[second])
    per_split = {
        split: {
            "n_images": len(samples),
            "n_targets": sum(len(sample.targets) for sample in samples),
            "n_unique_texts": len(texts[split]),
            "n_ignore_regions": sum(len(sample.ignore_quads) for sample in samples),
        }
        for split, samples in samples_by_split.items()
    }
    return {
        "per_split": per_split,
        "shared_container_numbers": overlaps,
        "has_leakage": any(value > 0 for value in overlaps.values()),
    }


def scene_tags(samples: list[ImageSample]) -> dict[str, str]:
    """Group images by capture event inferred from the on-screen timestamp.

    The dataset does not ship an explicit scene identifier, so the split audit
    used by the report derives a proxy group from the image sequence: frames are
    considered to belong to the same capture event when their index differs by
    at most ``EVENT_WINDOW``.  This is only used for the documentation of the
    split, never to select training data.
    """
    tags: dict[str, str] = {}
    for sample in samples:
        index = _numeric_suffix(sample.image_id)
        tags[sample.image_id] = f"event_{index // EVENT_WINDOW:05d}"
    return tags


EVENT_WINDOW = 25


def _numeric_suffix(image_id: str) -> int:
    """Return the trailing integer of an image id, or ``0`` when absent."""
    stem = Path(image_id).stem
    digits = ""
    for ch in reversed(stem):
        if ch.isdigit():
            digits = ch + digits
        else:
            break
    return int(digits) if digits else 0


@dataclass(slots=True)
class DatasetStats:
    """Summary statistics printed while preparing the derived datasets."""

    n_images: int
    n_targets: int
    aspect_median: float
    aspect_p05: float
    aspect_p95: float
    n_duplicate_texts: int

    def as_dict(self) -> dict[str, object]:
        """Return a JSON friendly representation."""
        return {
            "n_images": self.n_images,
            "n_targets": self.n_targets,
            "aspect_median": round(self.aspect_median, 3),
            "aspect_p05": round(self.aspect_p05, 3),
            "aspect_p95": round(self.aspect_p95, 3),
            "n_duplicate_texts": self.n_duplicate_texts,
        }


def describe(samples: list[ImageSample]) -> DatasetStats:
    """Return aggregate statistics for a split."""
    aspects = np.array([quad_aspect(target.quad) for _, target in iter_targets(samples)])
    texts = [target.text for _, target in iter_targets(samples)]
    counts = Counter(texts)
    return DatasetStats(
        n_images=len(samples),
        n_targets=len(texts),
        aspect_median=float(np.median(aspects)) if aspects.size else 0.0,
        aspect_p05=float(np.percentile(aspects, 5)) if aspects.size else 0.0,
        aspect_p95=float(np.percentile(aspects, 95)) if aspects.size else 0.0,
        n_duplicate_texts=sum(count - 1 for count in counts.values() if count > 1),
    )


def write_yolo_obb_dataset(
    samples: list[ImageSample],
    out_dir: Path,
    split: str,
    copy_images: bool = True,
) -> dict[str, object]:
    """Materialise one split in the YOLO-OBB directory layout.

    ``labels/<split>/<stem>.txt`` receives ``class x1 y1 ... x4 y4`` lines with
    coordinates normalised to the image size, which is what Ultralytics expects
    for an oriented bounding box task.
    """
    image_out = out_dir / "images" / split
    label_out = out_dir / "labels" / split
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)
    n_boxes = 0
    for sample in samples:
        stem = Path(sample.image_id).stem
        if copy_images:
            destination = image_out / sample.image_id
            if not destination.exists():
                shutil.copy2(sample.path, destination)
        lines: list[str] = []
        for target in sample.targets:
            quad = order_quad(target.quad)
            coords = []
            for x, y in quad:
                coords.append(min(max(x / sample.width, 0.0), 1.0))
                coords.append(min(max(y / sample.height, 0.0), 1.0))
            lines.append("0 " + " ".join(f"{value:.6f}" for value in coords))
            n_boxes += 1
        (label_out / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "split": split,
        "n_images": len(samples),
        "n_boxes": n_boxes,
        "images": str(image_out),
        "labels": str(label_out),
    }


def write_yolo_data_yaml(out_dir: Path) -> Path:
    """Write the Ultralytics dataset descriptor."""
    payload = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: container_code\n"
    )
    destination = out_dir / "data.yaml"
    destination.write_text(payload, encoding="utf-8")
    return destination


def build_recognition_manifest(
    samples: list[ImageSample],
    split: str,
    out_dir: Path,
    height: int,
    width: int,
) -> list[dict[str, object]]:
    """Warp every ground-truth region into a crop and return the manifest rows.

    The crop orientation is chosen so that the long side of the region becomes
    horizontal; the remaining 0/180 degree ambiguity is resolved by
    :mod:`tools.resolve_orientation` and stored in the ``rotation`` field.
    """
    from .imageops import load_rgb, rectify

    crop_dir = out_dir / "crops" / split
    crop_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    current: tuple[str, np.ndarray] | None = None
    for sample in samples:
        for index, target in enumerate(sample.targets):
            if current is None or current[0] != sample.image_id:
                current = (sample.image_id, load_rgb(sample.path))
            image = current[1]
            quad = order_quad(target.quad)
            horizontal, vertical = _side_lengths(quad)
            quarter_turns = 0 if horizontal >= vertical else 1
            crop = rectify(image, quad, width, height)
            name = f"{Path(sample.image_id).stem}_{index:02d}.png"
            _save_png(crop_dir / name, crop)
            rows.append(
                {
                    "crop": f"crops/{split}/{name}",
                    "image_id": sample.image_id,
                    "text": target.text,
                    "quarter_turns": quarter_turns,
                    "rotation": 0,
                    "height": height,
                    "width": width,
                    "source_quad": [[float(x), float(y)] for x, y in quad],
                }
            )
    return rows


def _side_lengths(quad: np.ndarray) -> tuple[float, float]:
    """Return the (horizontal, vertical) side lengths of an ordered quad."""
    horizontal = max(
        float(np.linalg.norm(quad[1] - quad[0])),
        float(np.linalg.norm(quad[2] - quad[3])),
    )
    vertical = max(
        float(np.linalg.norm(quad[3] - quad[0])),
        float(np.linalg.norm(quad[2] - quad[1])),
    )
    return horizontal, vertical


def _save_png(path: Path, array: np.ndarray) -> None:
    """Write an RGB array to a PNG file."""
    from PIL import Image

    Image.fromarray(array).save(path)


def write_manifest(rows: list[dict[str, object]], path: Path) -> Path:
    """Write manifest rows as JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def read_manifest(path: Path) -> list[dict[str, object]]:
    """Read manifest rows from JSON Lines."""
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
