"""Tests for the grading metrics."""

from __future__ import annotations

import numpy as np
import pytest

from ccr import metrics
from ccr.types import Prediction, Target


def _target(text: str, offset: float = 0.0) -> Target:
    """Build a target rectangle at a horizontal offset."""
    quad = np.array(
        [
            [10.0 + offset, 10.0],
            [110.0 + offset, 10.0],
            [110.0 + offset, 30.0],
            [10.0 + offset, 30.0],
        ]
    )
    return Target(quad=quad, text=text)


def _prediction(
    text: str, offset: float = 0.0, score: float = 0.9, rejected: bool = False
) -> Prediction:
    """Build a prediction rectangle at a horizontal offset."""
    return Prediction(
        quad=_target(text).quad + np.array([offset, 0.0]), text=text, score=score, rejected=rejected
    )


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("", "", 0),
        ("", "ABC", 3),
        ("ABC", "", 3),
        ("ABC", "ABC", 0),
        ("ABC", "ABD", 1),
        ("CSQU3054383", "CSQU3054384", 1),
        ("CSQU3054383", "CSQU30543", 2),
    ],
)
def test_edit_distance(a: str, b: str, expected: int) -> None:
    """Levenshtein distance is the count of single character edits."""
    assert metrics.edit_distance(a, b) == expected


def test_match_targets_pairs_by_iou() -> None:
    """A perfect overlap is matched with IoU 1."""
    records = metrics.match_targets([_target("CSQU3054383")], [_prediction("CSQU3054383")])
    assert len(records) == 1
    assert records[0].iou == pytest.approx(1.0)
    assert records[0].correct


def test_match_targets_respects_the_iou_threshold() -> None:
    """A prediction shifted too far is not matched."""
    records = metrics.match_targets([_target("CSQU3054383")], [_prediction("CSQU3054383", 90.0)])
    assert records == []


def test_match_targets_is_one_to_one() -> None:
    """Two targets cannot share a single prediction."""
    records = metrics.match_targets(
        [_target("CSQU3054383"), _target("GLDU9758184")],
        [_prediction("CSQU3054383")],
    )
    assert len(records) == 1


def test_match_targets_prefers_the_higher_iou() -> None:
    """The greedy pass assigns the best overlap first."""
    predictions = [_prediction("CSQU3054383"), _prediction("CSQU3054383", 60.0)]
    records = metrics.match_targets([_target("CSQU3054383")], predictions)
    assert len(records) == 1
    assert records[0].pred_index == 0


def test_evaluate_split_perfect() -> None:
    """A perfect run scores 100 percent on every headline metric."""
    targets = [_target("CSQU3054383"), _target("GLDU9758184", 200.0)]
    predictions = [_prediction("CSQU3054383"), _prediction("GLDU9758184", 200.0)]
    result = metrics.evaluate_split(targets, predictions)
    assert result["whole_string_accuracy"] == pytest.approx(1.0)
    assert result["cer"] == pytest.approx(0.0)
    assert result["det_recall"] == pytest.approx(1.0)
    assert result["reject_rate"] == pytest.approx(0.0)
    assert result["grade"] == "excellent"


def test_evaluate_split_counts_a_single_character_error() -> None:
    """One wrong character ruins the whole string but barely moves the CER."""
    targets = [_target("CSQU3054383")]
    predictions = [_prediction("CSQU3054384")]
    result = metrics.evaluate_split(targets, predictions)
    assert result["whole_string_accuracy"] == pytest.approx(0.0)
    assert result["cer"] == pytest.approx(1 / 11)
    assert result["det_recall"] == pytest.approx(1.0)


def test_evaluate_split_counts_rejection_as_wrong() -> None:
    """Rejected targets stay in the denominator of the accuracy metric."""
    targets = [_target("CSQU3054383")]
    predictions = [_prediction("CSQU3054383", rejected=True)]
    result = metrics.evaluate_split(targets, predictions)
    assert result["whole_string_accuracy"] == pytest.approx(0.0)
    assert result["reject_rate"] == pytest.approx(1.0)
    assert result["n_rejected"] == 1


def test_evaluate_split_counts_detection_misses() -> None:
    """A missed region contributes its full length to the CER denominator."""
    targets = [_target("CSQU3054383"), _target("GLDU9758184", 200.0)]
    predictions = [_prediction("CSQU3054383")]
    result = metrics.evaluate_split(targets, predictions)
    assert result["whole_string_accuracy"] == pytest.approx(0.5)
    assert result["det_recall"] == pytest.approx(0.5)
    assert result["cer"] == pytest.approx(11 / 22)


def test_evaluate_split_handles_empty_input() -> None:
    """No targets and no predictions does not divide by zero."""
    result = metrics.evaluate_split([], [])
    assert result["whole_string_accuracy"] == 0.0
    assert result["cer"] == 0.0
    assert result["grade"] == "fail"


@pytest.mark.parametrize(
    ("accuracy", "expected"),
    [(0.99, "excellent"), (0.94, "excellent"), (0.91, "good"), (0.86, "pass"), (0.5, "fail")],
)
def test_grade_bands(accuracy: float, expected: str) -> None:
    """The grade bands match section 2.4 of the brief."""
    assert metrics.grade(accuracy) == expected


def test_per_image_matching_ignores_other_frames() -> None:
    """A prediction from another frame must never satisfy a target.

    All frames share the same pixel space, so a global match pairs boxes across
    frames whenever they overlap - which is common, because container numbers sit
    at similar screen positions.  Here frame A has a target but no prediction, and
    frame B contains a prediction carrying frame A's string at the very same
    coordinates.  A global match therefore scores frame A as correct; per-image
    matching correctly scores both frames as wrong.
    """
    frame_a = _target("CSQU3054383")
    frame_b = _target("GLDU9758184")
    foreign = Prediction(quad=_target("CSQU3054383").quad, text="CSQU3054383", score=0.9)
    image_pairs = [([frame_a], []), ([frame_b], [foreign])]

    per_image = metrics.evaluate_split([frame_a, frame_b], [foreign], image_pairs=image_pairs)
    assert per_image["n_matched"] == 1
    assert per_image["whole_string_accuracy"] == pytest.approx(0.0)

    # The global path is what the harness used to do; documented here so nobody
    # reintroduces it by dropping ``image_pairs``.
    global_view = metrics.evaluate_split([frame_a, frame_b], [foreign])
    assert global_view["whole_string_accuracy"] == pytest.approx(0.5)


def test_per_image_matching_accepts_in_frame_pairs() -> None:
    """A correct in-frame pair still counts, and extra boxes are false positives."""
    target = _target("CSQU3054383")
    prediction = _prediction("CSQU3054383")
    other = _prediction("GLDU9758184", 300.0)
    result = metrics.evaluate_split(
        [target],
        [prediction, other],
        image_pairs=[([target], [prediction, other])],
    )
    assert result["n_matched"] == 1
    assert result["whole_string_accuracy"] == pytest.approx(1.0)
    assert result["n_false_positives"] == 1


def test_reading_order_accuracy_counts_complete_frames_only() -> None:
    """A frame with a missed target is reported separately from an order error."""
    left = _target("CSQU3054383", 0.0)
    right = _target("GLDU9758184", 200.0)
    lower = _target("TIIU5290490", 0.0)
    lower.quad[:, 1] += 200.0
    good = metrics.reading_order_accuracy(
        [
            (
                [left, right, lower],
                [
                    _prediction("CSQU3054383"),
                    _prediction("GLDU9758184", 200.0),
                    _prediction("TIIU5290490"),
                ],
            )
        ]
    )
    assert good["n_multi_target_images"] == 1
    assert good["n_incomplete"] == 1
    assert good["reading_order_accuracy"] == pytest.approx(0.0)


def test_confusion_report_ranks_by_frequency() -> None:
    """Character substitutions are counted against the ground truth."""
    from ccr.types import MatchRecord

    records = [
        MatchRecord(0, 0, 0.9, False, False, "CSQU3054384", "CSQU3054383"),
        MatchRecord(1, 1, 0.9, False, False, "CSQU3054384", "CSQU3054383"),
        MatchRecord(2, 2, 0.9, False, False, "CSQU3054380", "CSQU3054383"),
        MatchRecord(3, 3, 0.9, True, False, "CSQU3054383", "CSQU3054383"),
    ]
    report = metrics.confusion_report(records, limit=5)
    assert report[0] == {"gt": "3", "pred": "4", "count": 2}


def test_confusion_report_on_empty_input() -> None:
    """No mismatches means an empty report."""
    assert metrics.confusion_report([]) == []
