"""Inference wrapper around the eleven-slot recogniser."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from ..charset import decode
from ..types import RecognizerOutput
from .model import build_model


class SlotRecognizerRunner:
    """Load a trained :class:`~ccr.rec.model.SlotRecognizer` and run inference."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cpu",
    ) -> None:
        import torch

        self.device = device
        self.torch = torch
        payload = torch.load(str(checkpoint), map_location=device, weights_only=False)
        self.height = int(payload["height"])
        self.width = int(payload["width"])
        config = payload.get("model_config", {})
        if payload.get("architecture") == "pretrained":
            from .pretrained import build_pretrained_model

            self.model = build_pretrained_model(**config)
        else:
            self.model = build_model(**config)
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(device).eval()
        self.mean = float(payload.get("mean", 127.5))
        self.std = float(payload.get("std", 64.0))

    def preprocess(self, crop: npt.NDArray[np.uint8]) -> object:
        """Convert an ``(H, W)`` or ``(H, W, 3)`` crop into a normalised tensor."""
        import torch

        array = crop
        if array.ndim == 3:
            array = (
                0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]
            ).astype(np.uint8)
        tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
        tensor = (tensor - self.mean) / self.std
        return tensor.unsqueeze(0).unsqueeze(0).to(self.device)

    def recognize(self, crop: npt.NDArray[np.uint8]) -> RecognizerOutput:
        """Return the decoded string, its score and the per-slot probabilities."""
        if crop.shape[:2] != (self.height, self.width):
            import cv2

            crop = cv2.resize(crop, (self.width, self.height), interpolation=cv2.INTER_AREA)
        tensor = self.preprocess(crop)
        with self.torch.no_grad():
            probs = [p[0].cpu().numpy() for p in self.model.predict_proba(tensor)]
        indices = [int(np.argmax(p)) for p in probs]
        maxima = np.array([float(p[i]) for p, i in zip(probs, indices, strict=True)], np.float32)
        text = decode(indices)
        score = float(np.exp(np.mean(np.log(np.clip(maxima, 1e-6, 1.0)))))
        return RecognizerOutput(text=text, score=score, slot_probs=probs)
