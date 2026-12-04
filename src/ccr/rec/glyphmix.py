"""Compose new container numbers out of *real* glyphs.

Rationale: the model's remaining error is dominated by container numbers it has
never seen, not by image quality.  Real data only covers 627 distinct strings, but
the eleven characters of every crop are individually labelled — roughly twelve
thousand real glyphs in genuine paint, lighting and blur.  Recombining them gives
an unlimited supply of new, structurally valid container numbers whose appearance
is drawn from the true distribution, with no synthetic-font domain gap.

A composed sample starts from a randomly chosen real crop (so the background,
corrugation and illumination are real) and overwrites each of its eleven cells with
a glyph of the character required at that slot.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from ..charset import N_SLOTS, SLOT_VOCABS, encode
from ..iso6346 import check_digit


class GlyphBank:
    """Real glyph cells indexed by slot and character."""

    def __init__(self, path: str | Path) -> None:
        payload = np.load(str(path))
        self.height = int(payload["height"][0])
        self.cell_width = int(payload["cell_width"][0])
        self.cells: list[list[npt.NDArray[np.uint8]]] = []
        filled = 0
        total = 0
        for slot in range(N_SLOTS):
            per_slot: list[npt.NDArray[np.uint8]] = []
            for label_index in range(len(SLOT_VOCABS[slot])):
                key = f"s{slot}_c{label_index}"
                total += 1
                if key in payload:
                    per_slot.append(np.asarray(payload[key], dtype=np.uint8))
                    filled += 1
                else:
                    per_slot.append(np.zeros((0, self.height, self.cell_width), np.uint8))
            self.cells.append(per_slot)
        self.coverage = filled / max(1, total)
        if filled == 0:
            raise ValueError(f"glyph bank {path} is empty")

    def is_available(self, slot: int, char: str) -> bool:
        """Return whether the bank holds at least one glyph for this slot/char."""
        return len(self.cells[slot][SLOT_VOCABS[slot].index(char)]) > 0


class GlyphMixer:
    """Compose random valid container numbers from real glyph cells."""

    def __init__(self, bank: GlyphBank, backgrounds: npt.NDArray[np.uint8]) -> None:
        if backgrounds.ndim != 4:
            raise ValueError("backgrounds must be (N, 1, H, W)")
        self.bank = bank
        self.backgrounds = backgrounds
        self.height = backgrounds.shape[2]
        self.width = backgrounds.shape[3]

    def available_chars(self, slot: int) -> str:
        """Return the characters the bank actually holds for *slot*."""
        bank = self.bank
        return "".join(
            ch for ch in SLOT_VOCABS[slot] if len(bank.cells[slot][SLOT_VOCABS[slot].index(ch)])
        )

    def sample(self, rng: np.random.Generator) -> tuple[npt.NDArray[np.uint8], str] | None:
        """Return one composed ``(image, text)`` pair, or ``None`` if impossible."""
        for _ in range(12):
            text = self._random_code(rng)
            if text is None:
                continue
            if not all(self.bank.is_available(slot, ch) for slot, ch in enumerate(text)):
                continue
            canvas = self.backgrounds[int(rng.integers(0, len(self.backgrounds)))][0].copy()
            for slot, ch in enumerate(text):
                cells = self.bank.cells[slot][SLOT_VOCABS[slot].index(ch)]
                cell = cells[int(rng.integers(0, len(cells)))].astype(np.float32)
                left = slot * self.bank.cell_width
                target = canvas[:, left : left + self.bank.cell_width].astype(np.float32)
                canvas[:, left : left + self.bank.cell_width] = _transfer_glyph(cell, target)
            return canvas, text
        return None

    def _random_code(self, rng: np.random.Generator) -> str | None:
        """Return a checksum-consistent code built only from available glyphs.

        Sampling per slot from the characters the bank really holds keeps the
        acceptance rate high (the equipment-category slot, for instance, is almost
        always ``U`` in real data) while still preserving the ISO 6346 relation:
        the body is drawn first and the eleventh character follows from it.
        """
        body = ""
        for slot in range(10):
            choices = self.available_chars(slot)
            if not choices:
                return None
            body += str(rng.choice(list(choices)))
        digit = str(check_digit(body))
        if not self.bank.is_available(10, digit):
            return None
        return body + digit


def _transfer_glyph(
    cell: npt.NDArray[np.float32], target: npt.NDArray[np.float32]
) -> npt.NDArray[np.uint8]:
    """Paste the *strokes* of *cell* onto *target*.

    Copying the whole cell would leave a visible rectangular seam whose background
    brightness comes from a different container.  Instead the glyph is separated
    from its own background and re-composited at the target's local brightness, so
    only the strokes transfer.
    """
    border = np.concatenate([cell[0].ravel(), cell[-1].ravel()])
    cell_background = float(np.median(border))
    target_background = float(np.median(np.concatenate([target[0].ravel(), target[-1].ravel()])))
    difference = cell - cell_background
    magnitude = float(np.abs(difference).max())
    if magnitude < 4.0:
        return target.astype(np.uint8)
    mask = np.abs(difference) > max(5.0, 0.30 * magnitude)
    composed = np.where(mask, difference + target_background, target)
    return np.clip(composed, 0, 255).astype(np.uint8)


class GlyphMixDataset:
    """Dataset that renders composed samples on demand."""

    def __init__(self, mixer: GlyphMixer, count: int, seed: int) -> None:
        self.mixer = mixer
        self.count = int(count)
        self.seed = seed

    def __len__(self) -> int:
        """Return the number of composed samples per epoch."""
        return self.count

    def __getitem__(self, position: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Render sample number ``position`` deterministically."""
        rng = np.random.default_rng((self.seed * 7919 + position) % (2**32))
        composed = self.mixer.sample(rng)
        if composed is None:
            image = np.zeros((self.mixer.height, self.mixer.width), dtype=np.uint8)
            text = "AAAA0000000"
        else:
            image, text = composed
        array = (image.astype(np.float32) - 127.5) / 64.0
        return array[None, :, :], np.asarray(encode(text), dtype=np.int64)
