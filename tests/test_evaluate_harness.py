"""Tests that drive the evaluation harness with a stub pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ccr import evaluate
from ccr.config import DataConfig
from ccr.types import Prediction, Target


def _quad(offset: float = 0.0) -> np.ndarray:
    """A 100x20 rectangle."""
    return np.array(
        [
            [10.0 + offset, 10.0],
            [110.0 + offset, 10.0],
            [110.0 + offset, 30.0],
            [10.0 + offset, 30.0],
        ]
    )


class _StubPipeline:
    """Pipeline that returns canned predictions per image path."""

    def __init__(self, mapping: dict[str, list[Prediction]]) -> None:
        self.mapping = mapping
        self.device = "cpu"

    def predict_image(self, path: str) -> list[Prediction]:
        """Return the canned predictions for *path*."""
        return self.mapping[path]


def _write_split(root: Path, split: str, rows: list[dict[str, object]]) -> None:
    """Create a split directory."""
    (root / split / "images").mkdir(parents=True, exist_ok=True)
    with (root / split / "annotations.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _record(image_id: str, text: str) -> dict[str, object]:
    """One annotation record."""
    return {
        "image_id": image_id,
        "width": 200,
        "height": 120,
        "targets": [
            {
                "bbox": [10.0, 10.0, 110.0, 30.0],
                "polygon": [[10.0, 10.0], [110.0, 10.0], [110.0, 30.0], [10.0, 30.0]],
                "text": text,
            }
        ],
        "ignore_regions": [],
    }


def test_collect_and_evaluate(tmp_path: Path) -> None:
    """A correct prediction yields a perfect metric block."""
    from ccr.dataset import load_split

    _write_split(tmp_path, "val", [_record("v1.jpg", "CSQU3054383")])
    config = DataConfig(root=tmp_path)
    samples = load_split("val", config)
    stub = _StubPipeline(
        {samples[0].path: [Prediction(quad=_quad(), text="CSQU3054383", score=0.9)]}
    )
    collected = evaluate._collect(stub, samples)
    assert len(collected.targets) == 1
    assert len(collected.predictions) == 1
    assert collected.failures == []
    assert len(collected.latencies) == 1
    result = evaluate.evaluate_split(
        collected.targets,
        collected.predictions,
        0.5,
        image_pairs=collected.image_pairs,
    )
    assert result["whole_string_accuracy"] == 1.0


def test_collect_records_failures(tmp_path: Path) -> None:
    """A wrong reading lands in the failure dump with a taxonomy label."""
    from ccr.dataset import load_split

    _write_split(tmp_path, "val", [_record("v1.jpg", "CSQU3054383")])
    samples = load_split("val", DataConfig(root=tmp_path))
    stub = _StubPipeline(
        {samples[0].path: [Prediction(quad=_quad(), text="CSQU3054384", score=0.9)]}
    )
    collected = evaluate._collect(stub, samples)
    assert len(collected.failures) == 1
    assert collected.failures[0]["kind"] == "single_char_error"
    assert collected.failures[0]["gt"] == "CSQU3054383"


def test_collect_without_failure_analysis(tmp_path: Path) -> None:
    """Failure collection can be switched off."""
    from ccr.dataset import load_split

    _write_split(tmp_path, "val", [_record("v1.jpg", "CSQU3054383")])
    samples = load_split("val", DataConfig(root=tmp_path))
    stub = _StubPipeline({samples[0].path: []})
    collected = evaluate._collect(stub, samples, collect_failures=False)
    assert collected.failures == []


def test_load_split_raises_for_an_unknown_split(tmp_path: Path) -> None:
    """A split that does not exist stops the harness with a message."""
    _write_split(tmp_path, "val", [_record("v1.jpg", "CSQU3054383")])
    with pytest.raises(SystemExit):
        evaluate._load_split("train", DataConfig(root=tmp_path))


def test_dataset_audit(tmp_path: Path) -> None:
    """The audit helper returns the leakage report."""
    _write_split(tmp_path, "train", [_record("t1.jpg", "CSQU3054383")])
    _write_split(tmp_path, "val", [_record("v1.jpg", "GLDU9758184")])
    audit = evaluate.dataset_audit(DataConfig(root=tmp_path))
    assert audit["has_leakage"] is False


def test_main_writes_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``main`` writes metrics.json and failures.json."""
    _write_split(tmp_path, "val", [_record("v1.jpg", "CSQU3054383")])
    monkeypatch.setattr(evaluate, "DATA", DataConfig(root=tmp_path))
    samples = evaluate._load_split("val", DataConfig(root=tmp_path))
    stub = _StubPipeline(
        {samples[0].path: [Prediction(quad=_quad(), text="CSQU3054383", score=0.9)]}
    )

    import ccr.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "load_pipeline", lambda *_, **__: stub)
    out = tmp_path / "metrics.json"
    code = evaluate.main(["--split", "val", "--out", str(out)])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["metrics"]["whole_string_accuracy"] == 1.0
    assert (tmp_path / "failures.json").exists()


def test_target_and_prediction_helpers() -> None:
    """The dataclasses expose the contract dictionary."""
    target = Target(quad=_quad(), text="CSQU3054383")
    assert target.as_list()[0] == [10.0, 10.0]
    prediction = Prediction(quad=_quad(), text="CSQU3054383", score=0.5)
    assert prediction.as_dict()["text"] == "CSQU3054383"
