"""Visualisation helpers used for the report and the failure analysis.

Only Pillow is required, which keeps the figures reproducible in a minimal
environment.  Every function writes a PNG and returns its path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import Prediction, Target

GREEN = (40, 200, 90)
RED = (230, 60, 60)
ORANGE = (245, 160, 40)
BLUE = (70, 140, 240)


def draw_predictions(
    image: np.ndarray,
    predictions: list[Prediction],
    targets: list[Target] | None = None,
    out_path: str | Path = "prediction.png",
    title: str | None = None,
) -> Path:
    """Draw ground truth in blue or green and predictions in red.

    A prediction is drawn green when it matches a ground-truth string, orange
    when it is rejected and red otherwise.
    """
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width = max(2, int(round(min(canvas.size) / 300)))
    if targets:
        for target in targets:
            _outline(draw, target.quad, BLUE, width)
    truth = {target.text for target in targets} if targets else set()
    for prediction in predictions:
        if prediction.rejected:
            colour = ORANGE
        elif prediction.text in truth:
            colour = GREEN
        else:
            colour = RED
        _outline(draw, prediction.quad, colour, width + 1)
        label = f"{prediction.text} {prediction.score:.2f}"
        _label(draw, prediction.quad, label, colour)
    if title:
        draw.rectangle([0, 0, canvas.size[0], 26], fill=(0, 0, 0))
        draw.text((8, 6), title, fill=(255, 255, 255))
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return destination


def _outline(draw: object, quad: np.ndarray, colour: tuple[int, int, int], width: int) -> None:
    """Draw the closed outline of a quad."""
    points = [(float(x), float(y)) for x, y in np.asarray(quad).reshape(4, 2)]
    draw.line(points + [points[0]], fill=colour, width=width)  # type: ignore[attr-defined]


def _label(
    draw: object,
    quad: np.ndarray,
    text: str,
    colour: tuple[int, int, int],
) -> None:
    """Draw a small filled label above the quad."""
    q = np.asarray(quad).reshape(4, 2)
    x = float(q[:, 0].min())
    y = float(q[:, 1].min()) - 14
    draw.rectangle([x, y, x + 7 * len(text) + 8, y + 13], fill=colour)  # type: ignore[attr-defined]
    draw.text((x + 4, y + 1), text, fill=(0, 0, 0))  # type: ignore[attr-defined]


def crops_grid(
    crops: list[np.ndarray],
    labels: list[str],
    out_path: str | Path,
    columns: int = 4,
    scale: int = 2,
) -> Path:
    """Lay out rectified crops in a labelled grid for the report."""
    from PIL import Image, ImageDraw

    if not crops:
        raise ValueError("no crops to draw")
    cell_width = max(crop.shape[1] for crop in crops) * scale
    cell_height = max(crop.shape[0] for crop in crops) * scale + 18
    rows = (len(crops) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * cell_width, rows * cell_height), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for index, (crop, label) in enumerate(zip(crops, labels, strict=True)):
        row, column = divmod(index, columns)
        image = Image.fromarray(crop).convert("RGB")
        image = image.resize((image.width * scale, image.height * scale), Image.LANCZOS)
        x = column * cell_width
        y = row * cell_height
        canvas.paste(image, (x, y))
        draw.text((x + 4, y + image.height + 2), label[:44], fill=(230, 230, 230))
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return destination


def crop_from_predictions(
    image: np.ndarray,
    quad: np.ndarray,
    width: int = 320,
    height: int = 48,
) -> np.ndarray:
    """Return the rectified crop for a quad, for figure rendering."""
    from .imageops import rectify

    return rectify(image, quad, width, height)


def confidence_heatmap(
    crop: np.ndarray,
    slot_probs: list[np.ndarray],
    text: str,
    out_path: str | Path,
    scale: int = 2,
) -> Path:
    """Render one crop with its eleven per-slot distributions.

    Section 2.7 of the brief lets the teacher ask for the intermediate
    visualisation (detection boxes and a per-character heat map) of ten test
    images: this produces the character half of that figure - the strip with slot
    boundaries, the predicted character, and a bar for how much probability mass
    the winning class received.
    """
    from PIL import Image, ImageDraw

    height, width = crop.shape[:2]
    if crop.ndim == 2:
        crop_image = Image.fromarray(crop).convert("RGB")
    else:
        crop_image = Image.fromarray(crop).convert("RGB")
    crop_image = crop_image.resize((width * scale, height * scale), Image.LANCZOS)
    bar_height = 26
    canvas = Image.new("RGB", (width * scale, height * scale + bar_height + 14), (18, 18, 18))
    canvas.paste(crop_image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    slot_width = width * scale / len(slot_probs)
    for index, probabilities in enumerate(slot_probs):
        left = int(round(index * slot_width))
        right = int(round((index + 1) * slot_width))
        peak = float(np.max(probabilities))
        colour = (60, 200, 90) if peak > 0.8 else (245, 170, 40) if peak > 0.45 else (230, 70, 70)
        draw.rectangle([left, 0, right - 1, height * scale - 1], outline=colour)
        bar = int(peak * bar_height)
        draw.rectangle(
            [
                left + 2,
                height * scale + 14 + bar_height - bar,
                right - 3,
                height * scale + 14 + bar_height,
            ],
            fill=colour,
        )
        label = text[index] if index < len(text) else "?"
        draw.text((left + 3, height * scale + bar_height + 1), label, fill=(230, 230, 230))
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return destination
