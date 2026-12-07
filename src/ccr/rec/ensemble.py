"""Probability-averaging ensemble of slot recognisers.

With roughly a thousand training crops a single recogniser still has noticeable
variance between runs.  Averaging the per-slot probabilities of independently
seeded models is the cheapest variance reduction available: it costs one extra
forward pass per crop (well inside the latency budget) and needs no new data.

The ensemble exposes the same ``recognize`` interface as
:class:`~ccr.rec.infer.SlotRecognizerRunner`, so the pipeline does not care which
one it was given.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from ..charset import decode
from ..types import RecognizerOutput
from .infer import SlotRecognizerRunner


class EnsembleRunner:
    """Average the per-slot probabilities of several recognisers."""

    def __init__(
        self, checkpoints: list[str | Path], device: str = "cpu", half: bool = False
    ) -> None:
        if not checkpoints:
            raise ValueError("an ensemble needs at least one checkpoint")
        self.members = [SlotRecognizerRunner(path, device, half=half) for path in checkpoints]
        self.device = device
        first = self.members[0]
        self.height = first.height
        self.width = first.width
        for member in self.members[1:]:
            if (member.height, member.width) != (self.height, self.width):
                raise ValueError("ensemble members disagree on the input geometry")

    def recognize(self, crop: npt.NDArray[np.uint8]) -> RecognizerOutput:
        """Return the ensemble reading of *crop*."""
        probabilities = [member.recognize(crop).slot_probs for member in self.members]
        averaged = [
            np.mean([member_slots[slot] for member_slots in probabilities], axis=0)
            for slot in range(len(probabilities[0]))
        ]
        indices = [int(np.argmax(row)) for row in averaged]
        maxima = np.array([float(row[i]) for row, i in zip(averaged, indices, strict=True)])
        score = float(np.exp(np.mean(np.log(np.clip(maxima, 1e-6, 1.0)))))
        return RecognizerOutput(text=decode(indices), score=score, slot_probs=averaged)

    def recognize_batch(self, crops: list[npt.NDArray[np.uint8]]) -> list[RecognizerOutput]:
        """Return the ensemble reading of every crop in one pass per member."""
        per_member = [member.recognize_batch(crops) for member in self.members]
        outputs: list[RecognizerOutput] = []
        for index in range(len(crops)):
            averaged = [
                np.mean([member[index].slot_probs[slot] for member in per_member], axis=0)
                for slot in range(len(per_member[0][index].slot_probs))
            ]
            indices = [int(np.argmax(row)) for row in averaged]
            maxima = np.array([float(row[i]) for row, i in zip(averaged, indices, strict=True)])
            score = float(np.exp(np.mean(np.log(np.clip(maxima, 1e-6, 1.0)))))
            outputs.append(RecognizerOutput(text=decode(indices), score=score, slot_probs=averaged))
        return outputs

    def __len__(self) -> int:
        """Return the number of ensemble members."""
        return len(self.members)
