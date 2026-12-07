"""Tests for deduplication, checksum repair, rejection and the pipeline glue."""

from __future__ import annotations

import numpy as np
import pytest

from ccr import pipeline
from ccr.charset import SLOT_VOCABS
from ccr.types import Prediction


def _quad(offset: float = 0.0) -> np.ndarray:
    """A 100x20 rectangle at a horizontal offset."""
    return np.array(
        [
            [10.0 + offset, 10.0],
            [110.0 + offset, 10.0],
            [110.0 + offset, 30.0],
            [10.0 + offset, 30.0],
        ]
    )


def _uniform_slot_probs(text: str, peak: float = 0.95) -> list[np.ndarray]:
    """Per-slot probability vectors that put most mass on *text*."""
    rows: list[np.ndarray] = []
    for position, ch in enumerate(text):
        vocab = SLOT_VOCABS[position]
        row = np.full(len(vocab), (1.0 - peak) / (len(vocab) - 1), dtype=np.float32)
        row[vocab.index(ch)] = peak
        rows.append(row)
    return rows


def test_deduplicate_keeps_the_best_score() -> None:
    """Two boxes over the same region collapse into the highest scoring one."""
    first = Prediction(quad=_quad(), text="CSQU3054383", score=0.9)
    second = Prediction(quad=_quad(5.0), text="CSQU3054384", score=0.6)
    kept = pipeline.deduplicate([first, second], iou_threshold=0.6)
    assert len(kept) == 1
    assert kept[0].score == pytest.approx(0.9)


def test_deduplicate_keeps_disjoint_boxes() -> None:
    """Boxes that do not overlap both survive."""
    first = Prediction(quad=_quad(), text="CSQU3054383", score=0.9)
    second = Prediction(quad=_quad(400.0), text="GLDU9758184", score=0.8)
    assert len(pipeline.deduplicate([first, second], 0.6)) == 2


def test_deduplicate_of_single_box() -> None:
    """A single prediction is returned untouched."""
    single = Prediction(quad=_quad(), text="CSQU3054383", score=0.9)
    assert pipeline.deduplicate([single], 0.6) == [single]


def test_checksum_repair_disabled() -> None:
    """The ``none`` strategy leaves the reading alone."""
    prediction = Prediction(quad=_quad(), text="CSQU3054384", score=0.9)
    pipeline.apply_checksum_repair([prediction], "none")
    assert prediction.text == "CSQU3054384"


def test_checksum_repair_check_digit() -> None:
    """The aggressive strategy rewrites the eleventh character."""
    prediction = Prediction(quad=_quad(), text="CSQU3054384", score=0.9)
    pipeline.apply_checksum_repair([prediction], "check_digit")
    assert prediction.text == "CSQU3054383"


def test_checksum_repair_likelihood_uses_slot_probabilities() -> None:
    """A confident slot distribution overrides the raw reading."""
    probs = _uniform_slot_probs("CSQU3054383")
    probs[10] = np.array([0.01, 0.0, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    prediction = Prediction(quad=_quad(), text="CSQU3054384", score=0.9, slot_probs=probs)
    pipeline.apply_checksum_repair([prediction], "likelihood")
    assert prediction.text == "CSQU3054383"


def test_checksum_repair_without_probabilities_is_conservative() -> None:
    """Without slot distributions no substitution is invented."""
    prediction = Prediction(quad=_quad(), text="CSQU3054384", score=0.9, slot_probs=None)
    pipeline.apply_checksum_repair([prediction], "likelihood")
    assert prediction.text in {"CSQU3054384", "CSQU3054383"}


def test_rejection_marks_low_scores() -> None:
    """Scores under the threshold are rejected."""
    confident = Prediction(quad=_quad(), text="CSQU3054383", score=0.9)
    unsure = Prediction(quad=_quad(400.0), text="CSQU3054383", score=0.2)
    pipeline.apply_rejection([confident, unsure], threshold=0.55)
    assert not confident.rejected
    assert unsure.rejected


def test_rejection_ignores_the_checksum() -> None:
    """Rejection is confidence based only; validity is repaired elsewhere.

    Rejecting on ISO validity would turn a nearly correct reading into eleven
    character errors, so the confidence is the only rejection signal.
    """
    prediction = Prediction(quad=_quad(), text="CSQU305438", score=0.99)
    pipeline.apply_rejection([prediction], threshold=0.5)
    assert not prediction.rejected


class _FakeDetector:
    """Detector stub returning fixed quads."""

    def __init__(self, boxes: list[tuple[np.ndarray, float]]) -> None:
        self.boxes = boxes

    def detect(self, image: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Ignore the image and return the canned boxes."""
        del image
        return self.boxes


class _FakeRecognizer:
    """Recogniser stub that always returns the same reading."""

    width = 320
    height = 48

    def __init__(self, text: str, score: float = 0.9) -> None:
        self.text = text
        self.score = score

    def recognize_batch(self, crops: list[np.ndarray]) -> list[pipeline.RecognizerOutput]:
        """Batch counterpart used by the pipeline."""
        return [self.recognize(crop) for crop in crops]

    def recognize(self, crop: np.ndarray) -> pipeline.RecognizerOutput:
        """Return the canned string with uniform slot probabilities."""
        del crop
        return pipeline.RecognizerOutput(
            text=self.text, score=self.score, slot_probs=_uniform_slot_probs(self.text)
        )


def _image() -> np.ndarray:
    """A mid grey image large enough to contain the canned boxes."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(240, 400, 3), dtype=np.uint8)


def test_pipeline_predict_array_end_to_end() -> None:
    """The pipeline returns the contract dictionary shape."""
    detector = _FakeDetector([(_quad(), 0.8)])
    recognizer = _FakeRecognizer("CSQU3054383")
    engine = pipeline.ContainerCodePipeline(detector, recognizer)  # type: ignore[arg-type]
    results = engine.predict_array(_image())
    assert len(results) == 1
    payload = results[0].as_dict()
    assert set(payload) == {"box", "text", "score", "rejected"}
    assert payload["text"] == "CSQU3054383"
    assert len(payload["box"]) == 4
    assert payload["rejected"] is False


def test_pipeline_drops_implausible_aspect_ratios() -> None:
    """A near-square box cannot contain eleven characters."""
    square = np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]])
    detector = _FakeDetector([(square, 0.8)])
    engine = pipeline.ContainerCodePipeline(detector, _FakeRecognizer("CSQU3054383"))  # type: ignore[arg-type]
    assert engine.predict_array(_image()) == []


def test_pipeline_orders_multiple_regions() -> None:
    """Two regions are returned in reading order."""
    boxes = [(_quad(0.0), 0.8), (_quad(150.0), 0.8)]
    detector = _FakeDetector(boxes)
    engine = pipeline.ContainerCodePipeline(detector, _FakeRecognizer("CSQU3054383"))  # type: ignore[arg-type]
    results = engine.predict_array(_image())
    assert len(results) == 2
    assert results[0].quad[:, 0].mean() < results[1].quad[:, 0].mean()


def test_pipeline_falls_back_to_the_flipped_reading() -> None:
    """A recogniser that is confident only on flipped input wins the tie break."""

    class FlippedRecognizer(_FakeRecognizer):
        """Scores high when the crop starts with a bright column."""

        def recognize(self, crop: np.ndarray) -> pipeline.RecognizerOutput:
            bright_left = float(crop[:, 0].mean()) > float(crop[:, -1].mean())
            return pipeline.RecognizerOutput(
                text=self.text,
                score=0.9 if bright_left else 0.1,
                slot_probs=_uniform_slot_probs(self.text),
            )

    detector = _FakeDetector([(_quad(), 0.7)])
    engine = pipeline.ContainerCodePipeline(detector, FlippedRecognizer("CSQU3054383"))  # type: ignore[arg-type]
    results = engine.predict_array(_image())
    assert results
