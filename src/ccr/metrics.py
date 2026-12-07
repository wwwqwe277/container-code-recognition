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
    image_pairs: Sequence[tuple[Sequence[Target], Sequence[Prediction]]] | None = None,
) -> dict[str, object]:
    """Compute the full metric block for one split.

    ``image_pairs`` is the per-image view of the same data.  Supplying it is
    **strongly recommended**: matching has to happen inside one image.  All frames
    share the same 1920x1080 pixel space and container numbers sit at similar
    screen positions, so a global match would happily pair a prediction from one
    frame with an unrelated target in another frame and silently corrupt both the
    accuracy and the detection recall.  When it is omitted the targets and
    predictions are matched globally, which is only correct for single-image unit
    tests.
    """
    if image_pairs is None:
        image_pairs = [(gt_targets, predictions)]
        global_view = True
    else:
        global_view = False

    per_image_matches = [
        match_targets(image_targets, image_predictions, iou_threshold)
        for image_targets, image_predictions in image_pairs
    ]
    matches = [record for records in per_image_matches for record in records]
    if global_view:
        matches.sort(key=lambda record: record.gt_index)

    n_gt = sum(len(image_targets) for image_targets, _ in image_pairs)
    n_pred = sum(len(image_predictions) for _, image_predictions in image_pairs)
    n_matched = len(matches)
    n_correct = sum(1 for record in matches if record.correct)
    n_rejected = sum(
        1
        for _, image_predictions in image_pairs
        for prediction in image_predictions
        if prediction.rejected
    )

    # Character error rate and false positives are accumulated inside each image:
    # the match records carry *per image* indices, so any global bookkeeping with
    # those indices would be wrong.
    char_errors = 0
    char_total = 0
    false_positives = 0
    for (image_targets, image_predictions), records in zip(
        image_pairs, per_image_matches, strict=True
    ):
        by_target = {record.gt_index: record for record in records}
        for index, target in enumerate(image_targets):
            char_total += len(target.text)
            record = by_target.get(index)
            if record is None or record.rejected:
                char_errors += len(target.text)
            else:
                char_errors += edit_distance(target.text, record.pred_text)
        false_positives += len(image_predictions) - len(records)

    whole_string_accuracy = n_correct / n_gt if n_gt else 0.0
    cer = char_errors / char_total if char_total else 0.0
    det_recall = n_matched / n_gt if n_gt else 0.0
    reject_rate = n_rejected / n_pred if n_pred else 0.0

    text_only_correct = sum(
        1 for record in matches if record.pred_text == record.gt_text and not record.rejected
    )
    metrics: dict[str, object] = {
        "n_images": None if global_view else len(image_pairs),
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
        "mean_iou_matched": round(sum(record.iou for record in matches) / n_matched, 4)
        if n_matched
        else 0.0,
        "n_false_positives": false_positives,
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


def reading_order_accuracy(
    per_image: Sequence[tuple[Sequence[Target], Sequence[Prediction]]],
    iou_threshold: float = 0.5,
    rows: int = 2,
) -> dict[str, object]:
    """Score the reading order of multi-container images.

    Section 2.6 of the brief lists de-duplication plus reading-order output as a
    bonus item with a 95 % target.  A frame only counts when *every* annotated
    region is matched and the sequence of recognised strings follows the same
    top-to-bottom, left-to-right order as the ground truth.
    """
    from .geometry import reading_order

    multi = 0
    exact = 0
    missed = 0
    order_wrong = 0
    for image_targets, image_predictions in per_image:
        if len(image_targets) < 2:
            continue
        multi += 1
        gt_order = reading_order([target.quad for target in image_targets], rows=rows)
        pred_order = reading_order([prediction.quad for prediction in image_predictions], rows=rows)
        records = match_targets(image_targets, image_predictions, iou_threshold)
        by_prediction = {record.pred_index: record.gt_index for record in records}
        if len(by_prediction) != len(image_targets):
            missed += 1
            continue
        sequence = [by_prediction.get(index, -1) for index in pred_order]
        sequence = [value for value in sequence if value >= 0]
        if len(sequence) != len(gt_order):
            missed += 1
            continue
        if sequence == list(gt_order):
            exact += 1
        else:
            order_wrong += 1
    return {
        "n_multi_target_images": multi,
        "n_correct_order": exact,
        "n_order_wrong": order_wrong,
        "n_incomplete": missed,
        "reading_order_accuracy": round(exact / multi, 6) if multi else 0.0,
    }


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
