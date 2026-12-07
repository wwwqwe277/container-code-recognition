"""The trained pipeline: analyse one image and return predictions.

The module is deliberately free of hidden state so that ``predict()`` satisfies
the contract in section 1.4 of the brief: no network access, no label reads and
no dependence on global mutable state beyond the lazily created singleton
pipeline used by ``predict.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import INFERENCE, MODEL_DIR, InferenceConfig
from .geometry import (
    expand_quad,
    order_quad,
    polygon_iou,
    quad_aspect,
    quad_bounds,
    reading_order,
)
from .imageops import load_rgb, rectify
from .iso6346 import repair
from .types import Prediction, RecognizerOutput

MIN_ASPECT = 1.6
MAX_ASPECT = 40.0


def _scale_crop(crop: np.ndarray, factor: float) -> np.ndarray:
    """Zoom *crop* by *factor* around its centre, keeping the output size.

    A recogniser trained on boxes with a particular margin is sensitive to how
    much of the glyph the box captures; averaging several zoom levels makes the
    reading robust to the detector's residual box error.
    """
    if abs(factor - 1.0) < 1e-6:
        return crop
    import cv2

    height, width = crop.shape[:2]
    centre = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(centre, 0.0, factor)
    return cv2.warpAffine(
        crop,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


class ContainerCodePipeline:
    """End-to-end detector + recogniser + post-processing pipeline."""

    def __init__(
        self,
        detector: object,
        recognizer: object,
        config: InferenceConfig = INFERENCE,
        device: str = "cpu",
    ) -> None:
        self.detector = detector
        self.recognizer = recognizer
        self.config = config
        self.device = device

    def predict_image(self, image_path: str | Path) -> list[Prediction]:
        """Run the whole pipeline on one image file."""
        image = load_rgb(image_path)
        return self.predict_array(image)

    def predict_array(self, image: np.ndarray) -> list[Prediction]:
        """Run the whole pipeline on an RGB ``uint8`` array."""
        boxes = self.detector.detect(image)  # type: ignore[attr-defined]
        predictions: list[Prediction] = []
        for quad, det_score in boxes:
            if not self.config.min_aspect <= quad_aspect(quad) <= self.config.max_aspect:
                continue
            region = axis_aligned_quad(quad) if self.config.rectify_mode == "axis_aligned" else quad
            if self.config.box_scale != 1.0:
                region = expand_quad(region, self.config.box_scale - 1.0)
            output = self.read_region(image, region)
            predictions.append(
                Prediction(
                    quad=order_quad(quad),
                    text=output.text,
                    score=float(min(det_score, output.score)),
                    slot_probs=output.slot_probs,
                    raw_text=output.text,
                )
            )
        predictions = deduplicate(predictions, self.config.dedup_iou)
        predictions = apply_checksum_repair(predictions, self.config.checksum_repair)
        apply_rejection(predictions, self.config.reject_threshold)
        order = reading_order([p.quad for p in predictions])
        return [predictions[i] for i in order]

    def read_region(self, image: np.ndarray, quad: object) -> RecognizerOutput:
        """Recognise one text region, resolving the 0/180 degree ambiguity.

        The rectification already maps the long side of the region onto the
        horizontal axis, so only an upside-down reading remains ambiguous.  Both
        candidates are decoded and the one the recogniser is more confident
        about wins; for a model trained on upright text the flipped candidate
        collapses to a near-uniform distribution.
        """
        crop = rectify(image, quad, self.recognizer.width, self.recognizer.height)  # type: ignore[attr-defined]
        candidates = [
            self._read_one(_scale_crop(crop, factor)) for factor in self.config.tta_scales
        ]
        if len(candidates) == 1:
            return candidates[0]
        averaged = [
            np.mean([candidate.slot_probs[slot] for candidate in candidates], axis=0)
            for slot in range(len(candidates[0].slot_probs))
        ]
        indices = [int(np.argmax(row)) for row in averaged]
        maxima = np.array([float(row[i]) for row, i in zip(averaged, indices, strict=True)])
        from .charset import decode

        return RecognizerOutput(
            text=decode(indices),
            score=float(np.exp(np.mean(np.log(np.clip(maxima, 1e-6, 1.0))))),
            slot_probs=averaged,
        )

    def _read_one(self, crop: np.ndarray) -> RecognizerOutput:
        """Read one crop, resolving the 0/180 degree ambiguity when enabled."""
        if not self.config.orientation_tta:
            return self.recognizer.recognize(crop)  # type: ignore[attr-defined]
        upright, flipped = self.recognizer.recognize_batch(  # type: ignore[attr-defined]
            [crop, np.rot90(crop, k=2)]
        )
        if flipped.score > upright.score + 1e-9:
            return flipped
        return upright


def axis_aligned_quad(quad: object) -> np.ndarray:
    """Return the axis-aligned bounding box of *quad* as a canonical quad.

    Used only by the rectification ablation, which quantifies how much the
    perspective warp contributes over a plain rectangular crop.
    """
    x1, y1, x2, y2 = quad_bounds(quad)
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)


def deduplicate(predictions: list[Prediction], iou_threshold: float) -> list[Prediction]:
    """Drop duplicate detections of the same region, keeping the best score."""
    if len(predictions) <= 1:
        return predictions
    ranked = sorted(predictions, key=lambda p: p.score, reverse=True)
    kept: list[Prediction] = []
    for candidate in ranked:
        if any(polygon_iou(candidate.quad, other.quad) > iou_threshold for other in kept):
            continue
        kept.append(candidate)
    kept.sort(key=lambda p: (p.quad[:, 1].mean(), p.quad[:, 0].mean()))
    return kept


def apply_checksum_repair(predictions: list[Prediction], strategy: str) -> list[Prediction]:
    """Apply ISO 6346 correction to every prediction.

    ``none`` disables the step, ``check_digit`` force-rewrites the eleventh
    character and ``likelihood`` only accepts a checksum-consistent edit when it
    raises the recogniser likelihood of the string.
    """
    if strategy == "none":
        return predictions
    from .iso6346 import repair_check_digit_only

    for prediction in predictions:
        if strategy == "check_digit":
            result = repair_check_digit_only(prediction.text)
        elif strategy == "likelihood" and prediction.slot_probs is not None:
            scores = _slot_score_dicts(prediction.slot_probs)
            result = repair(prediction.text, scores, force_valid=False)
        else:
            result = repair(prediction.text, None, force_valid=False)
        prediction.text = result.code
    return predictions


def _slot_score_dicts(slot_probs: list[np.ndarray]) -> list[dict[str, float]]:
    """Convert per-slot probability vectors into per-slot dictionaries."""
    from .charset import SLOT_VOCABS

    return [
        {ch: float(prob) for ch, prob in zip(SLOT_VOCABS[pos], slot_probs[pos], strict=True)}
        for pos in range(len(slot_probs))
    ]


def apply_rejection(predictions: list[Prediction], threshold: float) -> None:
    """Mark low-confidence predictions as rejected in place.

    Only the confidence is used.  Rejecting on ISO 6346 validity would be
    tempting but harmful: a rejected target is still scored against the full
    11-character ground truth, so turning a nearly correct reading into a
    rejection makes both the whole-string accuracy and the CER worse.  Validity
    is repaired instead (see :func:`apply_checksum_repair`) and the residual
    invalid rate is reported as a diagnostic.
    """
    for prediction in predictions:
        prediction.rejected = bool(prediction.score < threshold)


def load_pipeline(
    model_dir: str | Path | None = None,
    device: str | None = None,
) -> ContainerCodePipeline:
    """Load the trained detector and recogniser from disk.

    When ``recognizer_ensemble.json`` is present it lists the checkpoints that
    make up a probability-averaging ensemble; otherwise the single
    ``recognizer.pt`` is used.
    """
    import json

    from .config import resolve_device
    from .det.yolo_obb import YoloObbDetector
    from .rec.ensemble import EnsembleRunner
    from .rec.infer import SlotRecognizerRunner

    directory = Path(model_dir) if model_dir is not None else MODEL_DIR
    runtime = resolve_device(device)
    detector = YoloObbDetector(directory / "detector.pt", device=runtime)
    ensemble_file = directory / "recognizer_ensemble.json"
    if ensemble_file.exists():
        members = json.loads(ensemble_file.read_text(encoding="utf-8"))["checkpoints"]
        recognizer: object = EnsembleRunner(
            [directory / name for name in members], runtime, half=INFERENCE.recognizer_half
        )
    else:
        recognizer = SlotRecognizerRunner(
            directory / "recognizer.pt", device=runtime, half=INFERENCE.recognizer_half
        )
    return ContainerCodePipeline(detector, recognizer, INFERENCE, runtime)
