"""Position-aware character vocabulary for 11-character container numbers.

Because ISO 6346 fixes the alphabet of each position (letters for the owner
code, digits for the serial and the check digit) the recogniser can be trained
as eleven independent softmax heads whose label spaces are tiny: 26 classes for
the first four slots and 10 classes for the remaining seven.  This removes
almost all of the ambiguity a generic 36-way OCR classifier would face.
"""

from __future__ import annotations

from .iso6346 import CODE_LENGTH, DIGITS, LETTERS

N_SLOTS: int = CODE_LENGTH
LETTER_SLOTS: int = 4
DIGIT_SLOTS: int = CODE_LENGTH - LETTER_SLOTS


def slot_vocab(position: int) -> str:
    """Return the allowed characters at ``position`` (0-based)."""
    if not 0 <= position < N_SLOTS:
        raise IndexError(f"position {position} outside 0..{N_SLOTS - 1}")
    return LETTERS if position < LETTER_SLOTS else DIGITS


SLOT_VOCABS: tuple[str, ...] = tuple(slot_vocab(i) for i in range(N_SLOTS))
SLOT_SIZES: tuple[int, ...] = tuple(len(v) for v in SLOT_VOCABS)
CHAR_TO_INDEX: tuple[dict[str, int], ...] = tuple(
    {ch: i for i, ch in enumerate(vocab)} for vocab in SLOT_VOCABS
)


def encode(text: str) -> list[int]:
    """Encode an 11-character code into per-slot class indices."""
    if len(text) != N_SLOTS:
        raise ValueError(f"expected {N_SLOTS} characters, got {len(text)}")
    out: list[int] = []
    for pos, ch in enumerate(text):
        try:
            out.append(CHAR_TO_INDEX[pos][ch])
        except KeyError as exc:
            raise ValueError(f"character {ch!r} invalid at slot {pos}") from exc
    return out


def decode(indices: list[int] | tuple[int, ...]) -> str:
    """Decode per-slot class indices back into a string."""
    if len(indices) != N_SLOTS:
        raise ValueError(f"expected {N_SLOTS} indices, got {len(indices)}")
    chars = []
    for pos, idx in enumerate(indices):
        vocab = SLOT_VOCABS[pos]
        if not 0 <= idx < len(vocab):
            raise IndexError(f"index {idx} out of range for slot {pos}")
        chars.append(vocab[idx])
    return "".join(chars)


def is_position_valid(text: str) -> bool:
    """Return ``True`` when every character is legal at its position."""
    if len(text) != N_SLOTS:
        return False
    return all(ch in SLOT_VOCABS[pos] for pos, ch in enumerate(text))
