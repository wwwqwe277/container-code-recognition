"""Tests for the real-glyph recombination augmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ccr.charset import SLOT_VOCABS
from ccr.iso6346 import is_valid
from ccr.rec.glyphmix import GlyphBank, GlyphMixDataset, GlyphMixer


def _write_bank(
    path: Path, slots_with_chars: dict[int, str], height: int = 48, cell: int = 29
) -> Path:
    """Write a tiny glyph bank covering the requested slot/character pairs."""
    payload: dict[str, np.ndarray] = {
        "height": np.array([height]),
        "cell_width": np.array([cell]),
    }
    rng = np.random.default_rng(0)
    for slot, chars in slots_with_chars.items():
        for ch in chars:
            label_index = SLOT_VOCABS[slot].index(ch)
            block = rng.integers(0, 255, size=(2, height, cell), dtype=np.uint8)
            payload[f"s{slot}_c{label_index}"] = block
    np.savez_compressed(path, **payload)
    return path


ALL_LETTERS = SLOT_VOCABS[0]
ALL_DIGITS = SLOT_VOCABS[4]


@pytest.fixture()
def bank(tmp_path: Path) -> GlyphBank:
    """A bank that covers every slot and character."""
    slots = {0: ALL_LETTERS, 1: ALL_LETTERS, 2: ALL_LETTERS, 3: "UJZ"}
    for slot in range(4, 11):
        slots[slot] = ALL_DIGITS
    return GlyphBank(_write_bank(tmp_path / "bank.npz", slots))


@pytest.fixture()
def backgrounds() -> np.ndarray:
    """Four synthetic 320x48 backgrounds."""
    rng = np.random.default_rng(1)
    return rng.integers(0, 255, size=(4, 1, 48, 320 // 11 * 11), dtype=np.uint8)


def test_bank_reports_coverage(tmp_path: Path) -> None:
    """Only the bucket that was written counts as coverage."""
    slots = {0: "A", 4: "1"}
    loaded = GlyphBank(_write_bank(tmp_path / "b.npz", slots))
    assert 0.0 < loaded.coverage < 1.0
    assert loaded.is_available(0, "A")
    assert not loaded.is_available(0, "B")


def test_empty_bank_is_rejected(tmp_path: Path) -> None:
    """A bank without any bucket cannot be used."""
    empty = tmp_path / "empty.npz"
    np.savez_compressed(empty, height=np.array([48]), cell_width=np.array([29]))
    with pytest.raises(ValueError, match="empty"):
        GlyphBank(empty)


def test_mixer_produces_valid_codes(bank: GlyphBank, backgrounds: np.ndarray) -> None:
    """Composed strings satisfy the position alphabets and the checksum."""
    mixer = GlyphMixer(bank, backgrounds)
    rng = np.random.default_rng(0)
    produced = 0
    for _ in range(20):
        sample = mixer.sample(rng)
        if sample is None:
            continue
        image, text = sample
        produced += 1
        assert image.shape == backgrounds.shape[2:]
        assert len(text) == 11
        assert text[:4].isalpha() and text[4:].isdigit()
        assert is_valid(text)
    assert produced > 10


def test_mixer_returns_none_when_nothing_is_available(tmp_path: Path) -> None:
    """With no usable glyphs the mixer reports failure instead of crashing."""
    bank = GlyphBank(_write_bank(tmp_path / "tiny.npz", {0: "A", 1: "A", 2: "A", 3: "U"}))
    mixer = GlyphMixer(bank, np.zeros((1, 1, 48, 319), dtype=np.uint8))
    assert mixer.sample(np.random.default_rng(0)) is None


def test_mixer_rejects_bad_backgrounds(bank: GlyphBank) -> None:
    """Backgrounds must be a 4-D stack."""
    with pytest.raises(ValueError, match="backgrounds"):
        GlyphMixer(bank, np.zeros((1, 48, 319), dtype=np.uint8))


def test_dataset_renders_deterministically(bank: GlyphBank, backgrounds: np.ndarray) -> None:
    """The same index yields the same sample."""
    dataset = GlyphMixDataset(GlyphMixer(bank, backgrounds), 8, seed=3)
    assert len(dataset) == 8
    first_image, first_label = dataset[0]
    second_image, second_label = dataset[0]
    assert first_image.shape == (1, 48, 319)
    assert np.array_equal(first_image, second_image)
    assert np.array_equal(first_label, second_label)


def test_dataset_handles_an_impossible_sample(tmp_path: Path) -> None:
    """A sample that cannot be composed falls back to a zero image."""
    bank = GlyphBank(_write_bank(tmp_path / "tiny.npz", {0: "A", 1: "A", 2: "A", 3: "U"}))
    dataset = GlyphMixDataset(
        GlyphMixer(bank, np.zeros((1, 1, 48, 319), dtype=np.uint8)), 2, seed=0
    )
    image, label = dataset[1]
    assert image.shape == (1, 48, 319)
    assert label.shape == (11,)
