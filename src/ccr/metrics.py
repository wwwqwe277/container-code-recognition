"""Metrics used to grade the container-number recognition pipeline.

The definitions mirror section 2.4 of the course brief exactly:

``whole_string_accuracy``
    Numerator: ground-truth targets whose matched prediction has ``IoU >= 0.5``,
    is not rejected and whose 11 characters all match.  Denominator: every
    ground-truth target (misses, rejections and single character errors all
    count as wrong).
``cer``
    Summed character edit distance divided by the total number of ground-truth
    characters.  Misses and rejections are scored against the empty string.
``det_recall``
    Fraction of ground-truth regions matched one-to-one at ``IoU@0.5``.
``reject_rate``
    Rejected predictions divided by all predictions (capped at 8 % by the
    brief).
"""

from __future__ import annotations

from collections.abc import Sequence

from .geometry import polygon_iou
from .types import MatchRecord, Prediction, Target


def edit_distance(a: str, b: str) -> int:
    """Return the Levenshtein distance between *a* and *b*."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def match_targets(
    targets: Sequence[Target],
    predictions: Sequence[Prediction],
    iou_threshold: float = 0.5,
) -> list[MatchRecord]:
    """Greedily match predictions to targets one-to-one by descending IoU.

    Matching is constrained to ``IoU >= iou_threshold`` which is the protocol in
    section 2.4 of the brief.  Greedy overlap matching is the same approach the
    teacher's scoring script uses for detection recall.
    """
    if not targets or not predictions:
        return []
    pairs: list[tuple[float, int, int]] = []
    for ti, target in enumerate(targets):
        for pi, pred in enumerate(predictions):
            iou = polygon_iou(target.quad, pred.quad)
            if iou >= iou_threshold:
                pairs.append((iou, ti, pi))
    pairs.sort(key=lambda item: item[0], reverse=True)
    used_targets: set[int] = set()
    used_preds: set[int] = set()
    records: list[MatchRecord] = []
    for iou, ti, pi in pairs:
        if ti in used_targets or pi in used_preds:
            continue
        used_targets.add(ti)
        used_preds.add(pi)
        pred = predictions[pi]
        records.append(
            MatchRecord(
                gt_index=ti,
                pred_index=pi,
                iou=iou,
                correct=(not pred.rejected) and pred.text == targets[ti].text,
                rejected=pred.rejected,
                pred_text=pred.text,
                gt_text=targets[ti].text,
            )
        )
    records.sort(key=lambda record: record.gt_index)
    return records


def evaluate_split(
    gt_targets: Sequence[Target],
    predictions: Sequence[Prediction],
    iou_threshold: float = 0.5,
    per_image: Sequence[tuple[int, int]] | None = None,
) -> dict[str, object]:
    """Compute the full metric block for one split.

    ``per_image`` optionally maps each image to ``(n_targets, n_predictions)`` so
    that per-image false-positive statistics can be reported alongside.
    """
    matches = match_targets(gt_targets, predictions, iou_threshold)
    n_gt = len(gt_targets)
    n_pred = len(predictions)
    n_matched = len(matches)
    n_correct = sum(1 for m in matches if m.correct)
    n_rejected = sum(1 for p in predictions if p.rejected)

    char_errors = 0
    char_total = 0
    matched_pred_idx = {m.pred_index for m in matches}
    for record in matches:
        char_errors += edit_distance(record.gt_text, "" if record.rejected else record.pred_text)
        char_total += len(record.gt_text)
    for index, target in enumerate(gt_targets):
        if any(m.gt_index == index for m in matches):
            continue
        char_errors += len(target.text)
        char_total += len(target.text)

    whole_string_accuracy = n_correct / n_gt if n_gt else 0.0
    cer = char_errors / char_total if char_total else 0.0
    det_recall = n_matched / n_gt if n_gt else 0.0
    reject_rate = n_rejected / n_pred if n_pred else 0.0

    text_only_correct = sum(
        1 for record in matches if record.pred_text == record.gt_text and not record.rejected
    )
    metrics: dict[str, object] = {
        "n_images": len(per_image) if per_image is not None else None,
        "n_gt_targets": n_gt,
        "n_predictions": n_pred,
        "n_matched": n_matched,
        "n_rejected": n_rejected,
        "n_correct": n_correct,
        "n_text_only_correct": text_only_correct,
        "whole_string_accuracy": round(whole_string_accuracy, 6),
        "cer": round(cer, 6),
        "det_recall": round(det_recall, 6),
        "reject_rate": round(reject_rate, 6),
        "mean_iou_matched": round(sum(m.iou for m in matches) / n_matched, 4) if n_matched else 0.0,
        "precision_free_fp": n_pred - len(matched_pred_idx),
    }
    metrics["grade"] = grade(whole_string_accuracy)
    return metrics


PASS_THRESHOLD = 0.85
GOOD_THRESHOLD = 0.90
EXCELLENT_THRESHOLD = 0.94


def grade(whole_string_accuracy: float) -> str:
    """Map the headline metric onto the course grade bands."""
    if whole_string_accuracy >= EXCELLENT_THRESHOLD:
        return "excellent"
    if whole_string_accuracy >= GOOD_THRESHOLD:
        return "good"
    if whole_string_accuracy >= PASS_THRESHOLD:
        return "pass"
    return "fail"


def confusion_report(matches: Sequence[MatchRecord], limit: int = 10) -> list[dict[str, object]]:
    """Return the most frequent character confusions over matched records."""
    counter: dict[tuple[str, str], int] = {}
    for record in matches:
        if record.pred_text == record.gt_text:
            continue
        for pos in range(min(len(record.pred_text), len(record.gt_text))):
            pc = record.pred_text[pos]
            gc = record.gt_text[pos]
            if pc != gc:
                counter[(gc, pc)] = counter.get((gc, pc), 0) + 1
    ranked = sorted(counter.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [{"gt": gt, "pred": pred, "count": count} for (gt, pred), count in ranked]
