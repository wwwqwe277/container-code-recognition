"""Tests for the dataset loaders, the leakage audit and artefact writing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ccr import dataset
from ccr.config import DataConfig
from ccr.types import ImageSample, Target


def _write_split(root: Path, name: str, rows: list[dict[str, object]]) -> None:
    """Create a minimal split directory with annotations and images."""
    split = root / name
    (split / "images").mkdir(parents=True, exist_ok=True)
    with (split / "annotations.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _make_png(path: Path, width: int = 200, height: int = 120) -> None:
    """Write a small noise PNG used as a stand-in image."""
    from PIL import Image

    rng = np.random.default_rng(0)
    array = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(array).save(path)


def _record(image_id: str, text: str, width: int = 200, height: int = 120) -> dict[str, object]:
    """Build one annotations.jsonl record."""
    return {
        "image_id": image_id,
        "width": width,
        "height": height,
        "targets": [
            {
                "bbox": [10.0, 10.0, 150.0, 40.0],
                "polygon": [[10.0, 10.0], [150.0, 12.0], [148.0, 40.0], [12.0, 38.0]],
                "text": text,
            }
        ],
        "ignore_regions": [
            {
                "bbox": [160.0, 60.0, 190.0, 80.0],
                "polygon": [[160.0, 60.0], [190.0, 60.0], [190.0, 80.0], [160.0, 80.0]],
                "text": "45G1",
                "reason": "not_iso6346_valid_11",
            }
        ],
    }


@pytest.fixture()
def tiny_dataset(tmp_path: Path) -> DataConfig:
    """Create a two-split dataset on disk and return its configuration."""
    _write_split(tmp_path, "train", [_record("ctr_train_000001.jpg", "CSQU3054383")])
    _write_split(tmp_path, "val", [_record("ctr_val_000001.jpg", "GLDU9758184")])
    for split, name in (("train", "ctr_train_000001.jpg"), ("val", "ctr_val_000001.jpg")):
        _make_png(tmp_path / split / "images" / name)
    return DataConfig(root=tmp_path)


def test_load_split_reads_targets_and_ignores(tiny_dataset: DataConfig) -> None:
    """Targets and ignore regions are parsed into ordered quads."""
    samples = dataset.load_split("train", tiny_dataset)
    assert len(samples) == 1
    sample = samples[0]
    assert sample.image_id == "ctr_train_000001.jpg"
    assert sample.targets[0].text == "CSQU3054383"
    assert sample.targets[0].quad.shape == (4, 2)
    assert len(sample.ignore_quads) == 1


def test_load_split_reports_a_missing_directory(tmp_path: Path) -> None:
    """A missing annotations file produces an actionable error."""
    with pytest.raises(FileNotFoundError, match="CCR_DATA_ROOT"):
        dataset.load_split("train", DataConfig(root=tmp_path))


def test_load_all(tiny_dataset: DataConfig) -> None:
    """Both splits present on disk are loaded."""
    splits = dataset.load_all(tiny_dataset)
    assert set(splits) == {"train", "val"}


def test_leakage_report_detects_no_overlap(tiny_dataset: DataConfig) -> None:
    """The clean split reports zero shared container numbers."""
    report = dataset.leakage_report(dataset.load_all(tiny_dataset))
    assert report["has_leakage"] is False
    assert report["shared_container_numbers"]["train<->val"] == 0
    assert report["per_split"]["train"]["n_targets"] == 1


def test_leakage_report_detects_an_overlap(tiny_dataset: DataConfig) -> None:
    """A number present in both splits is flagged."""
    _write_split(
        tiny_dataset.root,
        "val",
        [_record("ctr_val_000001.jpg", "CSQU3054383")],
    )
    report = dataset.leakage_report(dataset.load_all(tiny_dataset))
    assert report["has_leakage"] is True
    assert report["shared_container_numbers"]["train<->val"] == 1


def test_describe(tiny_dataset: DataConfig) -> None:
    """Statistics are computed over the flattened targets."""
    stats = dataset.describe(dataset.load_split("train", tiny_dataset))
    assert stats.n_images == 1
    assert stats.n_targets == 1
    assert stats.aspect_median > 1.0
    assert stats.as_dict()["n_images"] == 1


def test_write_yolo_obb_dataset(tiny_dataset: DataConfig, tmp_path: Path) -> None:
    """Labels are normalised to the image size and use eight coordinates."""
    samples = dataset.load_split("train", tiny_dataset)
    out = tmp_path / "det"
    summary = dataset.write_yolo_obb_dataset(samples, out, "train", copy_images=False)
    assert summary["n_boxes"] == 1
    label = (out / "labels" / "train" / "ctr_train_000001.txt").read_text(encoding="utf-8")
    values = label.split()
    assert values[0] == "0"
    assert len(values) == 9
    assert all(0.0 <= float(v) <= 1.0 for v in values[1:])


def test_write_yolo_data_yaml(tmp_path: Path) -> None:
    """The descriptor names the single class."""
    path = dataset.write_yolo_data_yaml(tmp_path)
    content = path.read_text(encoding="utf-8")
    assert "container_code" in content
    assert "images/train" in content


def test_build_recognition_manifest(tiny_dataset: DataConfig, tmp_path: Path) -> None:
    """Crops are written and the manifest records the string."""
    samples = dataset.load_split("train", tiny_dataset)
    out = tmp_path / "rec"
    rows = dataset.build_recognition_manifest(samples, "train", out, height=48, width=320)
    assert len(rows) == 1
    assert rows[0]["text"] == "CSQU3054383"
    crop = out / str(rows[0]["crop"])
    assert crop.exists()
    from PIL import Image

    with Image.open(crop) as handle:
        assert handle.size == (320, 48)


def test_write_and_read_manifest(tmp_path: Path) -> None:
    """JSON Lines manifests survive a round trip."""
    rows = [{"crop": "a.png", "text": "CSQU3054383"}, {"crop": "b.png", "text": "GLDU9758184"}]
    path = dataset.write_manifest(rows, tmp_path / "m.jsonl")
    assert dataset.read_manifest(path) == rows


def test_iter_targets(tiny_dataset: DataConfig) -> None:
    """The helper yields one pair per target."""
    pairs = list(dataset.iter_targets(dataset.load_split("train", tiny_dataset)))
    assert len(pairs) == 1
    assert isinstance(pairs[0][1], Target)


def test_scene_tags_group_by_capture_event() -> None:
    """Images close in the sequence land in the same capture event."""
    samples = [
        ImageSample("ctr_train_000001.jpg", "a", 10, 10, []),
        ImageSample("ctr_train_000010.jpg", "b", 10, 10, []),
        ImageSample("ctr_train_000100.jpg", "c", 10, 10, []),
    ]
    tags = dataset.scene_tags(samples)
    assert tags["ctr_train_000001.jpg"] == tags["ctr_train_000010.jpg"]
    assert tags["ctr_train_000100.jpg"] != tags["ctr_train_000001.jpg"]
