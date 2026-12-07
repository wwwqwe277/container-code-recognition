#!/usr/bin/env python
"""Quantise the eleven-slot recogniser to int8 and measure the trade-off.

Section 2.6 of the brief lists "quantise the model, keep the accuracy drop under
1.5 points and halve the CPU latency" as a bonus item.  This script does exactly
that measurement:

1. export the recogniser to ONNX (fp32),
2. quantise it dynamically to int8 (the transformer's Linear layers dominate CPU
   time, and dynamic quantisation targets those),
3. compare whole-string accuracy and CPU latency for torch fp32 / onnx fp32 /
   onnx int8 on the same validation crops.

Usage::

    python tools/quantize_recognizer.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

BASE = PROJECT_ROOT / "data/derived/rec"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models/recognizer.pt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports/quantization.json"))
    parser.add_argument("--onnx-dir", default=str(PROJECT_ROOT / "models/onnx"))
    parser.add_argument("--max-crops", type=int, default=0)
    return parser.parse_args(argv)


def export_onnx(runner: object, destination: Path) -> Path:
    """Export the recogniser to ONNX with eleven named outputs."""
    import torch

    destination.parent.mkdir(parents=True, exist_ok=True)
    model = runner.model  # type: ignore[attr-defined]
    dummy = torch.zeros(1, 1, runner.height, runner.width, dtype=torch.float32)  # type: ignore[attr-defined]

    class Wrapper(torch.nn.Module):
        """Return the slot logits as a tuple so ONNX can emit them all."""

        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
            """Forward pass."""
            return tuple(self.inner(inputs))

    wrapper = Wrapper(model).eval()
    torch.onnx.export(
        wrapper,
        dummy,
        str(destination),
        input_names=["image"],
        output_names=[f"slot{index}" for index in range(11)],
        opset_version=17,
        dynamic_axes={"image": {0: "batch"}},
        dynamo=False,
    )
    return destination


def quantize(source: Path, destination: Path) -> Path:
    """Apply dynamic int8 quantisation."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(source), str(destination), weight_type=QuantType.QInt8)
    return destination


def score_onnx(
    session: object, images: np.ndarray, texts: list[str], mean: float, std: float
) -> tuple[float, float]:
    """Return (whole-string accuracy, median latency in milliseconds)."""
    from ccr.charset import decode

    latencies: list[float] = []
    correct = 0
    for index in range(len(images)):
        crop = images[index, 0]
        best: tuple[str, float] = ("", -1.0)
        for flip in (False, True):
            array = np.rot90(crop, 2) if flip else crop
            tensor = ((array.astype(np.float32) - mean) / std)[None, None]
            started = time.perf_counter()
            outputs = session.run(None, {"image": tensor})  # type: ignore[attr-defined]
            latencies.append((time.perf_counter() - started) * 1000.0)
            indices = [int(np.argmax(output[0])) for output in outputs]
            probabilities = [float(np.max(output[0])) for output in outputs]
            score = float(np.exp(np.mean(np.log(np.clip(probabilities, 1e-6, 1.0)))))
            if score > best[1]:
                best = (decode(indices), score)
        correct += int(best[0] == texts[index])
    return correct / len(images), statistics.median(latencies)


def score_torch(runner: object, images: np.ndarray, texts: list[str]) -> tuple[float, float]:
    """Return the same two numbers for the torch checkpoint."""
    latencies: list[float] = []
    correct = 0
    for index in range(len(images)):
        crop = images[index, 0]
        best: tuple[str, float] = ("", -1.0)
        for flip in (False, True):
            array = np.rot90(crop, 2) if flip else crop
            started = time.perf_counter()
            output = runner.recognize(array)  # type: ignore[attr-defined]
            latencies.append((time.perf_counter() - started) * 1000.0)
            if output.score > best[1]:
                best = (output.text, output.score)
        correct += int(best[0] == texts[index])
    return correct / len(images), statistics.median(latencies)


def main(argv: list[str] | None = None) -> int:
    """Run the export, the quantisation and the comparison."""
    args = parse_args(argv)
    import onnxruntime as ort

    from ccr.rec.data import load_crops
    from ccr.rec.infer import SlotRecognizerRunner

    images, texts = load_crops(BASE / "manifest_val_det.jsonl", BASE, apply_rotation=False)
    if args.max_crops:
        images, texts = images[: args.max_crops], texts[: args.max_crops]

    runner = SlotRecognizerRunner(Path(args.checkpoint), "cpu")
    onnx_dir = Path(args.onnx_dir)
    fp32_path = export_onnx(runner, onnx_dir / "recognizer_fp32.onnx")
    int8_path = quantize(fp32_path, onnx_dir / "recognizer_int8.onnx")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    fp32_session = ort.InferenceSession(str(fp32_path), options, providers=["CPUExecutionProvider"])
    int8_session = ort.InferenceSession(str(int8_path), options, providers=["CPUExecutionProvider"])

    results: dict[str, object] = {}
    for name, scorer in (
        ("torch_fp32", lambda: score_torch(runner, images, texts)),
        ("onnx_fp32", lambda: score_onnx(fp32_session, images, texts, runner.mean, runner.std)),
        ("onnx_int8", lambda: score_onnx(int8_session, images, texts, runner.mean, runner.std)),
    ):
        accuracy, latency = scorer()
        results[name] = {"accuracy": round(accuracy, 4), "median_ms": round(latency, 2)}
        print(f"{name:<12} acc={accuracy:.4f} median={latency:.2f} ms", flush=True)

    base_accuracy = float(results["torch_fp32"]["accuracy"])  # type: ignore[index]
    int8_accuracy = float(results["onnx_int8"]["accuracy"])  # type: ignore[index]
    base_latency = float(results["torch_fp32"]["median_ms"])  # type: ignore[index]
    int8_latency = float(results["onnx_int8"]["median_ms"])  # type: ignore[index]
    results["accuracy_drop_points"] = round((base_accuracy - int8_accuracy) * 100, 2)
    results["latency_speedup"] = round(base_latency / max(1e-9, int8_latency), 2)
    results["n_crops"] = len(images)
    results["checkpoint"] = Path(args.checkpoint).name
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"drop={results['accuracy_drop_points']:.2f}pt speedup={results['latency_speedup']:.2f}x -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
