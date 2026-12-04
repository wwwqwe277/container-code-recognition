"""Tests for the position-aware character vocabulary."""

from __future__ import annotations

import pytest

from ccr import charset


def test_vocabulary_sizes() -> None:
    """Letters for the owner code, digits for the serial and check digit."""
    assert charset.N_SLOTS == 11
    assert charset.SLOT_SIZES == (26, 26, 26, 26, 10, 10, 10, 10, 10, 10, 10)


def test_slot_vocab_rejects_out_of_range() -> None:
    """Only eleven slots exist."""
    with pytest.raises(IndexError):
        charset.slot_vocab(11)
    with pytest.raises(IndexError):
        charset.slot_vocab(-1)


def test_encode_decode_round_trip() -> None:
    """Encoding then decoding is the identity."""
    text = "CSQU3054383"
    assert charset.decode(charset.encode(text)) == text


def test_encode_rejects_illegal_position() -> None:
    """A digit in the owner code is not encodable."""
    with pytest.raises(ValueError, match="invalid at slot 0"):
        charset.encode("1SQU3054383")


def test_encode_requires_eleven_characters() -> None:
    """Truncated codes are rejected."""
    with pytest.raises(ValueError, match="expected 11"):
        charset.encode("CSQU")


def test_decode_requires_eleven_indices() -> None:
    """Too few indices are rejected."""
    with pytest.raises(ValueError, match="expected 11"):
        charset.decode([0, 1, 2])


def test_decode_rejects_index_out_of_vocabulary() -> None:
    """A letter index cannot address a digit slot."""
    indices = list(range(11))
    indices[5] = 20
    with pytest.raises(IndexError):
        charset.decode(indices)


def test_is_position_valid() -> None:
    """Structural validity only looks at the alphabets, not the checksum."""
    assert charset.is_position_valid("CSQU3054384")
    assert not charset.is_position_valid("CSQU305438X")
    assert not charset.is_position_valid("C5QU3054383")
    assert not charset.is_position_valid("SHORT")
