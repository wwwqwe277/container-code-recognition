"""Data pipeline and augmentation for the eleven-slot recogniser."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ..charset import encode


def load_manifest(path: str | Path) -> list[dict[str, object]]:
    """Read a recognition manifest written by ``tools/prepare_data.py``."""
    rows: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_crops(
    manifest_path: str | Path,
    cues_dir: str | Path,
    apply_rotation: bool = True,
) -> tuple[npt.NDArray[np.uint8], list[str]]:
    """Load every crop referenced by the manifest as a grayscale array stack.

    Returns ``(images, texts)`` where ``images`` has shape ``(N, 1, H, W)`` and
    dtype ``uint8``.  The ``rotation`` field of the manifest (0 or 2) is applied
    when ``apply_rotation`` is set, which yields upright text.
    """
    from PIL import Image

    rows = load_manifest(manifest_path)
    base = Path(cues_dir)
    height = int(rows[0]["height"])
    width = int(rows[0]["width"])
    images = np.zeros((len(rows), 1, height, width), dtype=np.uint8)
    texts: list[str] = []
    for index, row in enumerate(rows):
        with Image.open(base / str(row["crop"])) as handle:
            array = np.asarray(handle.convert("L"), dtype=np.uint8).copy()
        if array.shape != (height, width):
            raise ValueError(
                f"crop {row['crop']} has shape {array.shape}, expected {(height, width)}"
            )
        rotation = int(row.get("rotation", 0)) if apply_rotation else 0
        if rotation == 2:
            array = np.ascontiguousarray(array[:, ::-1])
        elif rotation == 1:
            array = np.ascontiguousarray(np.rot90(array, k=1))
        elif rotation == 3:
            array = np.ascontiguousarray(np.rot90(array, k=3))
        images[index, 0] = array
        texts.append(str(row["text"]))
    return images, texts


def encode_labels(texts: list[str]) -> npt.NDArray[np.int64]:
    """Encode strings as ``(N, 11)`` class index arrays."""
    return np.asarray([encode(text) for text in texts], dtype=np.int64)


def augment(
    image: npt.NDArray[np.uint8],
    rng: np.random.Generator,
    strength: float = 1.0,
) -> npt.NDArray[np.uint8]:
    """Apply photometric and geometric jitter to one ``(H, W)`` grayscale crop.

    The augmentations mirror the failure modes of container imagery: perspective
    from the gate camera, motion blur from the spreader, low light at night,
    rain and paint wear.  All of them are optional and drawn independently.
    """
    import cv2

    out = image.astype(np.float32)
    height, width = out.shape

    if rng.random() < 0.8 * strength:
        # Horizontal squash/stretch to emulate box slop and font variation.
        scale = float(rng.uniform(0.85, 1.15))
        new_w = max(16, int(round(width * scale)))
        resized = cv2.resize(out, (new_w, height), interpolation=cv2.INTER_LINEAR)
        if new_w > width:
            start = (new_w - width) // 2
            out = resized[:, start : start + width]
        else:
            canvas = np.full((height, width), float(out.mean()), dtype=np.float32)
            start = (width - new_w) // 2
            canvas[:, start : start + new_w] = resized
            out = canvas

    if rng.random() < 0.5 * strength:
        # Mild shear / rotation coming from the camera pose.
        angle = float(rng.uniform(-2.5, 2.5))
        shear = float(rng.uniform(-0.12, 0.12))
        centre = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
        matrix[0, 1] += shear
        out = cv2.warpAffine(
            out,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    if rng.random() < 0.85 * strength:
        # Box slop: the training crops come from exact ground-truth quads while
        # inference uses detector quads, which carry margin, a small rotation and
        # an off-centre shift.  Modelling that here is what closes the
        # train/deployment gap.
        #
        # The vertical range is deliberately wide.  Rectification stretches every
        # region to a fixed 320x48, so regions whose true aspect ratio is far from
        # the canonical one arrive vertically squashed or stretched; the measured
        # error rate on aspect 10-15 regions is 39% versus 11% on aspect 5-7.  A
        # +-40% vertical jitter teaches the recogniser to read both extremes.
        scale_x = float(rng.uniform(0.92, 1.10))
        scale_y = float(rng.uniform(0.70, 1.45))
        shift_x = float(rng.uniform(-0.035, 0.035)) * width
        shift_y = float(rng.uniform(-0.08, 0.08)) * height
        matrix = np.array(
            [
                [scale_x, 0.0, (1.0 - scale_x) * width / 2.0 + shift_x],
                [0.0, scale_y, (1.0 - scale_y) * height / 2.0 + shift_y],
            ],
            dtype=np.float32,
        )
        out = cv2.warpAffine(
            out,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    if rng.random() < 0.6 * strength:
        # Illumination gradient, as produced by a specular highlight.
        x_grad = np.linspace(-1.0, 1.0, width)[None, :]
        y_grad = np.linspace(-1.0, 1.0, height)[:, None]
        direction = rng.integers(0, 4)
        field = [x_grad, -x_grad, y_grad, -y_grad][int(direction)]
        amplitude = float(rng.uniform(0.0, 45.0))
        out = out + amplitude * field

    if rng.random() < 0.7 * strength:
        gamma = float(rng.uniform(0.65, 1.5))
        out = 255.0 * np.clip(out / 255.0, 0.0, 1.0) ** gamma

    if rng.random() < 0.7 * strength:
        contrast = float(rng.uniform(0.6, 1.35))
        mean = float(out.mean())
        out = (out - mean) * contrast + mean

    if rng.random() < 0.35 * strength:
        size = int(rng.integers(2, 5)) * 2 + 1
        out = cv2.GaussianBlur(out, (size, size), 0)

    if rng.random() < 0.25 * strength:
        # Horizontal motion blur from the moving spreader.
        kernel = np.zeros((1, int(rng.integers(5, 13))), dtype=np.float32)
        kernel[0, :] = 1.0 / kernel.shape[1]
        out = cv2.filter2D(out, -1, kernel)

    if rng.random() < 0.4 * strength:
        sigma = float(rng.uniform(0.0, 12.0))
        out = out + rng.normal(0.0, sigma, out.shape)

    if rng.random() < 0.25 * strength:
        # Paint wear: punch a couple of dark/bright blobs.
        for _ in range(int(rng.integers(1, 3))):
            cx = int(rng.integers(0, width))
            cy = int(rng.integers(0, height))
            radius = int(rng.integers(2, max(3, width // 25)))
            colour = float(rng.uniform(0, 255))
            cv2.circle(out, (cx, cy), radius, colour, -1)

    if rng.random() < 0.3 * strength:
        # Rain streaks.
        overlay = out.copy()
        for _ in range(int(rng.integers(3, 9))):
            x0 = int(rng.integers(0, width))
            y0 = int(rng.integers(0, height))
            x1 = x0 + int(rng.integers(-6, 6))
            y1 = y0 + int(rng.integers(8, 24))
            cv2.line(overlay, (x0, y0), (x1, y1), float(rng.uniform(120, 255)), 1)
        out = cv2.addWeighted(out, 0.85, overlay, 0.15, 0.0)

    return np.clip(out, 0, 255).astype(np.uint8)
