"""Classical (no-neural-network) recogniser used as the self-built baseline.

Design: given the rectifier's 320x48 strip the text is monospaced and tightly
cropped, so the eleven characters sit in eleven nearly equal cells.  Each cell
is normalised to 16x16 and classified by a nearest-neighbour vote over the glyph
templates collected from the *training* split.  No gradient descent is involved;
this is exactly the kind of hand-engineered pipeline the learned model has to
beat.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from ccr.charset import N_SLOTS, SLOT_VOCABS, decode


@dataclass
class GlyphTemplateBank:
    """Per-slot glyph templates with their character labels."""

    templates: list[list[npt.NDArray[np.float32]]] = field(
        default_factory=lambda: [[] for _ in range(N_SLOTS)]
    )
    labels: list[list[str]] = field(default_factory=lambda: [[] for _ in range(N_SLOTS)])

    def add(self, crop: npt.NDArray[np.uint8], text: str) -> None:
        """Slice *crop* into eleven cells and store each glyph."""
        for slot in range(N_SLOTS):
            cell = slice_cell(crop, slot)
            self.templates[slot].append(normalise(cell))
            self.labels[slot].append(text[slot])

    def n_templates(self) -> int:
        """Return the total number of stored glyphs."""
        return sum(len(items) for items in self.templates)


def slice_cell(crop: npt.NDArray[np.uint8], slot: int, width: int = 320) -> npt.NDArray[np.uint8]:
    """Return the image cell that holds character number ``slot``."""
    step = width / N_SLOTS
    left = int(round(slot * step))
    right = int(round((slot + 1) * step))
    return crop[:, left:right]


def normalise(cell: npt.NDArray[np.uint8], size: int = 16) -> npt.NDArray[np.float32]:
    """Resize and standardise a glyph cell to a unit-norm vector."""
    import cv2

    resized = cv2.resize(cell, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    resized -= resized.mean()
    norm = float(np.linalg.norm(resized))
    if norm < 1e-6:
        return resized.reshape(-1)
    return (resized / norm).reshape(-1)


class ClassicalRecognizer:
    """Nearest-neighbour glyph classifier with the same API as the learned model."""

    def __init__(self, bank: GlyphTemplateBank, width: int = 320, height: int = 48) -> None:
        self.bank = bank
        self.width = width
        self.height = height
        self._stacked = [
            np.stack(bank.templates[slot])
            if bank.templates[slot]
            else np.zeros((1, 256), np.float32)
            for slot in range(N_SLOTS)
        ]
        self._labels = [list(bank.labels[slot]) for slot in range(N_SLOTS)]

    def recognize(self, crop: npt.NDArray[np.uint8]) -> object:
        """Return the recognised string with a nearest-neighbour based score."""
        from ccr.pipeline import RecognizerOutput

        if crop.ndim == 3:
            crop = (0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]).astype(
                np.uint8
            )
        chosen: list[int] = []
        margins: list[float] = []
        for slot in range(N_SLOTS):
            vector = normalise(slice_cell(crop, slot, self.width))
            similarity = self._stacked[slot] @ vector
            rows = self.bank.labels[slot]
            if not rows:
                chosen.append(0)
                margins.append(0.0)
                continue
            labels = self._labels[slot]
            best_index = int(np.argmax(similarity))
            best_label = labels[best_index]
            best_score = float(similarity[best_index])
            rival = max(
                (float(similarity[i]) for i in range(len(labels)) if labels[i] != best_label),
                default=0.0,
            )
            chosen.append(SLOT_VOCABS[slot].index(best_label))
            margins.append(max(0.0, min(1.0, (best_score - rival) * 0.5 + 0.5)))
        text = decode(chosen)
        score = float(np.exp(np.mean(np.log(np.clip(margins, 1e-6, 1.0)))))
        return RecognizerOutput(text=text, score=score, slot_probs=np.zeros((N_SLOTS, 1)))
