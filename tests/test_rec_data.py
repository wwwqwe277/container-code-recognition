"""Tests for the recogniser data pipeline and its augmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ccr.charset import decode
from ccr.rec.data import augment, encode_labels, load_crops, load_manifest


def _make_crop(path: Path, value: int = 128) -> None:
    """Write a 320x48 grayscale crop."""
    from PIL import Image

    array = np.full((48, 320), value, dtype=np.uint8)
    array[:, 160:] = min(255, value + 40)
    Image.fromarray(array).save(path)


@pytest.fixture()
def manifest(tmp_path: Path) -> Path:
    """A two-row manifest with one flipped crop."""
    (tmp_path / "crops" / "train").mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "crop": "crops/train/a.png",
            "text": "CSQU3054383",
            "rotation": 0,
            "height": 48,
            "width": 320,
        },
        {
            "crop": "crops/train/b.png",
            "text": "GLDU9758184",
            "rotation": 2,
            "height": 48,
            "width": 320,
        },
    ]
    _make_crop(tmp_path / "crops" / "train" / "a.png")
    _make_crop(tmp_path / "crops" / "train" / "b.png", value=60)
    path = tmp_path / "manifest.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            import json

            handle.write(json.dumps(row) + "\n")
    return path


def test_load_manifest(manifest: Path) -> None:
    """The manifest reader keeps insertion order."""
    rows = load_manifest(manifest)
    assert [row["text"] for row in rows] == ["CSQU3054383", "GLDU9758184"]


def test_load_crops_applies_rotation(manifest: Path) -> None:
    """A rotation of two flips the crop horizontally."""
    images, texts = load_crops(manifest, manifest.parent)
    assert images.shape == (2, 1, 48, 320)
    assert texts == ["CSQU3054383", "GLDU9758184"]
    # The second crop was flipped, so its bright half is now on the left.
    assert images[1, 0, 0, 0] > images[1, 0, 0, -1]
    assert images[0, 0, 0, -1] > images[0, 0, 0, 0]


def test_load_crops_without_rotation(manifest: Path) -> None:
    """Disabling the rotation keeps the raw crop."""
    images, _ = load_crops(manifest, manifest.parent, apply_rotation=False)
    assert images[1, 0, 0, 0] < images[1, 0, 0, -1]


def test_load_crops_rejects_a_size_mismatch(tmp_path: Path) -> None:
    """A crop that does not match the manifest size is an error."""
    import json

    from PIL import Image

    (tmp_path / "crops" / "train").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((24, 100), dtype=np.uint8)).save(tmp_path / "crops/train/a.png")
    path = tmp_path / "m.jsonl"
    path.write_text(
        json.dumps({"crop": "crops/train/a.png", "text": "CSQU3054383", "height": 48, "width": 320})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected"):
        load_crops(path, tmp_path)


def test_encode_labels_round_trip() -> None:
    """Encoded labels decode back to the original strings."""
    labels = encode_labels(["CSQU3054383", "GLDU9758184"])
    assert labels.shape == (2, 11)
    for row, text in zip(labels, ["CSQU3054383", "GLDU9758184"], strict=True):
        assert decode([int(value) for value in row]) == text


def test_augment_preserves_shape_and_dtype() -> None:
    """Augmentation never changes the tensor geometry."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(48, 320), dtype=np.uint8)
    out = augment(image, rng)
    assert out.shape == image.shape
    assert out.dtype == np.uint8


def test_augment_is_deterministic_for_a_seed() -> None:
    """The same seed reproduces the same sample."""
    image = np.tile(np.arange(320, dtype=np.uint8), (48, 1))
    first = augment(image, np.random.default_rng(1234))
    second = augment(image, np.random.default_rng(1234))
    assert np.array_equal(first, second)


def test_augment_changes_the_image() -> None:
    """Different seeds produce different samples."""
    image = np.tile(np.arange(320, dtype=np.uint8), (48, 1))
    first = augment(image, np.random.default_rng(1))
    second = augment(image, np.random.default_rng(2))
    assert not np.array_equal(first, second)


def test_augment_handles_a_constant_image() -> None:
    """A flat crop does not blow up the contrast/gamma branches."""
    image = np.full((48, 320), 137, dtype=np.uint8)
    out = augment(image, np.random.default_rng(7), strength=1.0)
    assert out.shape == (48, 320)
