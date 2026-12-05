"""Evaluation harness: validation metrics, latency and failure analysis.

``make eval`` calls :func:`main`, which runs the trained pipeline over the
public validation split and writes ``reports/metrics.json`` plus a failure-case
dump used by the report.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import DATA, INFERENCE, REPORTS_DIR, DataConfig
from .dataset import leakage_report, load_all
from .metrics import confusion_report, evaluate_split, match_targets
from .types import ImageSample, Prediction, Target


@dataclass(slots=True)
class CollectionResult:
    """Everything one pass over a split produces."""

    targets: list[Target] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    failures: list[dict[str, object]] = field(default_factory=list)
    latencies: list[float] = field(default_factory=list)
    image_pairs: list[tuple[list[Target], list[Prediction]]] = field(default_factory=list)

    def matches(self, iou_threshold: float) -> list[object]:
        """Return the matches, computed per image."""
        return [
            record
            for image_targets, image_predictions in self.image_pairs
            for record in match_targets(image_targets, image_predictions, iou_threshold)
        ]


def _collect(
    pipeline: object,
    samples: list[ImageSample],
    collect_failures: bool = True,
) -> CollectionResult:
    """Run *pipeline* over *samples* and collect targets, predictions and timings."""
    result = CollectionResult()
    for sample in samples:
        start = time.perf_counter()
        outputs = pipeline.predict_image(sample.path)  # type: ignore[attr-defined]
        result.latencies.append((time.perf_counter() - start) * 1000.0)
        result.targets.extend(sample.targets)
        result.predictions.extend(outputs)
        result.image_pairs.append((list(sample.targets), list(outputs)))
        if collect_failures and sample.targets:
            records = match_targets(sample.targets, outputs, INFERENCE.match_iou)
            matched_gt = {record.gt_index for record in records}
            for index, target in enumerate(sample.targets):
                record = next((r for r in records if r.gt_index == index), None)
                if record is not None and record.correct:
                    continue
                result.failures.append(
                    {
                        "image_id": sample.image_id,
                        "gt": target.text,
                        "pred": record.pred_text if record else "",
                        "iou": round(record.iou, 4) if record else 0.0,
                        "rejected": record.rejected if record else False,
                        "kind": _classify_failure(record, index in matched_gt),
                    }
                )
    return result


def _classify_failure(record: object, matched: bool) -> str:
    """Bucket a failed target into one of the report's failure taxonomies."""
    if record is None or not matched:
        return "detection_miss"
    if getattr(record, "rejected", False):
        return "rejected"
    pred_text = getattr(record, "pred_text", "")
    gt_text = getattr(record, "gt_text", "")
    distance = sum(1 for a, b in zip(pred_text, gt_text, strict=False) if a != b) + abs(
        len(pred_text) - len(gt_text)
    )
    if distance == 1:
        return "single_char_error"
    if distance <= 3:
        return "multi_char_error"
    return "garbled"


def _latency_block(latencies: list[float]) -> dict[str, float]:
    """Summarise the per-image latency distribution in milliseconds."""
    if not latencies:
        return {}
    ordered = sorted(latencies)
    return {
        "mean_ms": round(statistics.fmean(latencies), 2),
        "median_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 2),
        "max_ms": round(max(latencies), 2),
        "n_images": float(len(latencies)),
    }


def _failure_summary(failures: list[dict[str, object]]) -> dict[str, int]:
    """Count failures per taxonomy bucket."""
    counts: dict[str, int] = {}
    for failure in failures:
        kind = str(failure["kind"])
        counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))


def main(argv: list[str] | None = None) -> int:
    """Command line entry point used by ``make eval``."""
    parser = argparse.ArgumentParser(description="Evaluate the container-code pipeline")
    parser.add_argument("--split", default=DATA.val_split)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--out", default=str(REPORTS_DIR / "metrics.json"))
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    from .pipeline import load_pipeline

    config: DataConfig = DATA
    samples = _load_split(args.split, config)
    if args.max_images:
        samples = samples[: args.max_images]
    pipeline = load_pipeline(args.model_dir, args.device)
    collected = _collect(pipeline, samples)
    metrics = evaluate_split(
        collected.targets,
        collected.predictions,
        INFERENCE.match_iou,
        image_pairs=collected.image_pairs,
    )
    metrics["n_images"] = len(samples)
    matches = collected.matches(INFERENCE.match_iou)

    payload: dict[str, object] = {
        "project": "container-code-recognition",
        "split": args.split,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": getattr(pipeline, "device", "cpu"),
        },
        "metrics": metrics,
        "grade": metrics["grade"],
        "latency": _latency_block(collected.latencies),
        "failure_taxonomy": _failure_summary(collected.failures),
        "top_confusions": confusion_report(matches, limit=12),
        "thresholds": {
            "whole_string_accuracy": {"pass": 0.85, "good": 0.90, "excellent": 0.94},
            "cer": {"pass": 0.06, "good": 0.03, "excellent": 0.015},
            "det_recall": {"pass": 0.90, "good": 0.95, "excellent": 0.98},
            "reject_rate_max": 0.08,
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    failure_path = out_path.parent / "failures.json"
    failure_path.write_text(
        json.dumps(collected.failures[:500], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"metrics": metrics, "latency": payload["latency"]}, indent=2))
    return 0


def _load_split(split: str, config: DataConfig) -> list[ImageSample]:
    """Load a split, tolerating a missing validation directory."""
    splits = load_all(config)
    if split not in splits:
        raise SystemExit(f"split {split!r} not found under {config.root}")
    return splits[split]


def dataset_audit(config: DataConfig = DATA) -> dict[str, object]:
    """Return the split audit block embedded in ``metrics.json``."""
    return leakage_report(load_all(config))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
