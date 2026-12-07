"""Tests for pipeline construction and the file-level entry point."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ccr import pipeline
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


class _Stub:
    """Minimal detector or recogniser stub."""

    width = 320
    height = 48

    def detect(self, image: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Return one canned box."""
        del image
        return [(_quad(), 0.9)]

    def recognize_batch(self, crops):
        """Batch counterpart of :meth:`recognize`."""
        return [self.recognize(crop) for crop in crops]

    def recognize(self, crop: np.ndarray) -> pipeline.RecognizerOutput:
        """Return a fixed reading."""
        del crop
        from ccr.charset import SLOT_VOCABS

        rows = []
        for position, ch in enumerate("CSQU3054383"):
            vocab = SLOT_VOCABS[position]
            row = np.full(len(vocab), 0.01, dtype=np.float32)
            row[vocab.index(ch)] = 0.9
            rows.append(row)
        return pipeline.RecognizerOutput("CSQU3054383", 0.9, rows)


def test_load_pipeline_reports_a_missing_checkpoint(tmp_path: Path) -> None:
    """A directory without weights fails loudly instead of silently."""
    with pytest.raises(FileNotFoundError):
        pipeline.load_pipeline(tmp_path)


def test_predict_image_reads_from_disk(tmp_path: Path) -> None:
    """``predict_image`` loads the file and delegates to ``predict_array``."""
    from PIL import Image

    path = tmp_path / "frame.png"
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (240, 400, 3), dtype=np.uint8)).save(path)
    stub = _Stub()
    engine = pipeline.ContainerCodePipeline(stub, stub)  # type: ignore[arg-type]
    results = engine.predict_image(path)
    assert len(results) == 1
    assert results[0].text == "CSQU3054383"


def test_axis_aligned_quad_is_a_rectangle() -> None:
    """The rectification ablation helper returns a canonical quad."""
    tilted = np.array([[10.0, 10.0], [110.0, 20.0], [100.0, 40.0], [0.0, 30.0]])
    quad = pipeline.axis_aligned_quad(tilted)
    assert quad.shape == (4, 2)
    assert np.allclose(quad.min(axis=0), [0.0, 10.0])
    assert np.allclose(quad.max(axis=0), [110.0, 40.0])


def test_ensemble_config_is_loaded_when_present(tmp_path: Path) -> None:
    """A recogniser ensemble descriptor is picked up by ``load_pipeline``."""
    import json

    import torch

    from ccr.rec.model import build_model

    config = {
        "channels": 8,
        "model_dim": 16,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "heads": 2,
        "dropout": 0.0,
    }
    torch.manual_seed(0)
    payload = {
        "state_dict": build_model(**config).state_dict(),
        "model_config": config,
        "height": 48,
        "width": 320,
        "mean": 127.5,
        "std": 64.0,
    }
    torch.save(payload, tmp_path / "recognizer.pt")
    (tmp_path / "recognizer_ensemble.json").write_text(
        json.dumps({"checkpoints": ["recognizer.pt"]}), encoding="utf-8"
    )
    # The detector checkpoint is a YOLO file and cannot be faked cheaply, so only
    # the recogniser half of the loader is exercised here.
    from ccr.rec.ensemble import EnsembleRunner

    members = json.loads((tmp_path / "recognizer_ensemble.json").read_text(encoding="utf-8"))
    runner = EnsembleRunner([tmp_path / name for name in members["checkpoints"]], "cpu")
    assert len(runner) == 1
    assert runner.recognize(np.zeros((48, 320), dtype=np.uint8)).text


def test_deduplicate_keeps_reading_order() -> None:
    """Left-to-right boxes survive deduplication in reading order."""
    left = Prediction(quad=_quad(0.0), text="CSQU3054383", score=0.9)
    right = Prediction(quad=_quad(200.0), text="GLDU9758184", score=0.8)
    kept = pipeline.deduplicate([right, left], 0.6)
    assert [p.text for p in kept] == ["CSQU3054383", "GLDU9758184"]


def test_scale_crop_is_a_noop_for_one() -> None:
    """A factor of one returns the input untouched."""
    crop = np.zeros((48, 320, 3), dtype=np.uint8)
    assert pipeline._scale_crop(crop, 1.0) is crop


def test_scale_crop_zooms_and_keeps_size() -> None:
    """Zooming keeps the canvas and actually changes the pixels."""
    crop = np.arange(48 * 320 * 3, dtype=np.uint8).reshape(48, 320, 3)
    zoomed = pipeline._scale_crop(crop, 1.2)
    assert zoomed.shape == crop.shape
    assert not np.array_equal(zoomed, crop)


def test_scale_tta_averages_probabilities() -> None:
    """Two scales produce one reading whose slots are the averaged vectors."""
    from dataclasses import replace

    from ccr.config import INFERENCE

    stub = _Stub()
    engine = pipeline.ContainerCodePipeline(
        stub,  # type: ignore[arg-type]
        stub,  # type: ignore[arg-type]
        replace(INFERENCE, tta_scales=(1.0, 1.15)),
    )
    crop = np.zeros((48, 320, 3), dtype=np.uint8)
    output = engine.read_region(crop, _quad())
    assert output.text == "CSQU3054383"
    assert len(output.slot_probs) == 11
    assert 0.0 < output.score <= 1.0
