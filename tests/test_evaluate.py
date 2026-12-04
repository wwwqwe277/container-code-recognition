"""Tests for the evaluation harness helpers."""

from __future__ import annotations

from ccr import evaluate
from ccr.config import INFERENCE, RECOGNIZER, DetectorConfig
from ccr.types import MatchRecord


def test_latency_block_summary() -> None:
    """Percentiles are computed from the sorted timings."""
    block = evaluate._latency_block([10.0, 20.0, 30.0, 40.0, 50.0])
    assert block["mean_ms"] == 30.0
    assert block["median_ms"] == 30.0
    assert block["p95_ms"] == 50.0
    assert block["max_ms"] == 50.0
    assert block["n_images"] == 5.0


def test_latency_block_of_no_samples() -> None:
    """An empty run produces an empty block."""
    assert evaluate._latency_block([]) == {}


def test_classify_failure_detection_miss() -> None:
    """An unmatched target is a detection miss."""
    assert evaluate._classify_failure(None, False) == "detection_miss"


def test_classify_failure_rejected() -> None:
    """A rejected match is tagged separately."""
    record = MatchRecord(0, 0, 0.9, False, True, "CSQU3054383", "CSQU3054383")
    assert evaluate._classify_failure(record, True) == "rejected"


def test_classify_failure_single_character() -> None:
    """One wrong character is its own bucket."""
    record = MatchRecord(0, 0, 0.9, False, False, "CSQU3054384", "CSQU3054383")
    assert evaluate._classify_failure(record, True) == "single_char_error"


def test_classify_failure_multi_character() -> None:
    """Two or three wrong characters form a bucket."""
    record = MatchRecord(0, 0, 0.9, False, False, "CSQU30543", "CSQU3054383")
    assert evaluate._classify_failure(record, True) == "multi_char_error"


def test_classify_failure_garbled() -> None:
    """A wildly different string is garbled."""
    record = MatchRecord(0, 0, 0.9, False, False, "XXXXXXXXXXX", "CSQU3054383")
    assert evaluate._classify_failure(record, True) == "garbled"


def test_failure_summary_sorts_by_count() -> None:
    """The taxonomy is ordered by frequency."""
    summary = evaluate._failure_summary(
        [{"kind": "detection_miss"}, {"kind": "rejected"}, {"kind": "detection_miss"}]
    )
    assert list(summary) == ["detection_miss", "rejected"]
    assert summary["detection_miss"] == 2


def test_inference_config_defaults_within_the_brief() -> None:
    """Thresholds stay inside the limits published in section 2.4."""
    assert 0.0 < INFERENCE.reject_threshold < 1.0
    assert INFERENCE.max_reject_rate <= 0.08
    assert INFERENCE.match_iou == 0.5


def test_recognizer_config_input_size() -> None:
    """The recogniser input keeps the roughly 6.7:1 aspect of a text line."""
    assert RECOGNIZER.width > RECOGNIZER.height
    assert 4.0 < RECOGNIZER.width / RECOGNIZER.height < 9.0


def test_detector_config_defaults() -> None:
    """Detection defaults are exposed for the reproducibility table."""
    config = DetectorConfig()
    assert config.image_size >= 640
    assert config.conf_threshold < config.iou_threshold or config.conf_threshold < 1.0
