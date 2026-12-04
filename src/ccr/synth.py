"""Synthetic container-number crops used to warm-start the recogniser.

Two problems motivate this module:

1. Only about a thousand real crops are available, which is thin for a
   transformer decoder.  Rendering synthetic strips multiplies the data.
2. The training crops arrive without a known reading direction (a container can
   be photographed upside down).  A recogniser that has only ever seen upright
   synthetic text is far more confident on upright real text than on flipped real
   text, which makes the 0/180 degree tie-break measurable and lets the crop
   manifest be labelled without any external OCR.

The renderer deliberately produces a wide range of fonts, contrasts and
degradations so the warm-up does not overfit to one look.
"""

from __future__ import annotations

import string
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .iso6346 import check_digit

LETTERS = string.ascii_uppercase
DIGITS = "0123456789"

FONT_CANDIDATES = (
    "C:/Windows/Fonts/ariblk.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/verdanab.ttf",
    "C:/Windows/Fonts/tahomabd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def available_fonts() -> list[str]:
    """Return the fonts that exist on this machine."""
    return [candidate for candidate in FONT_CANDIDATES if Path(candidate).exists()]


def random_code(rng: np.random.Generator) -> str:
    """Return a checksum-consistent random container number."""
    body = "".join(rng.choice(list(LETTERS), size=4))
    body += "".join(rng.choice(list(DIGITS), size=6))
    return body + str(check_digit(body))


def render_code(
    code: str,
    rng: np.random.Generator,
    width: int = 320,
    height: int = 48,
    fonts: list[str] | None = None,
) -> npt.NDArray[np.uint8]:
    """Render one container number as a degraded grayscale strip."""
    from PIL import Image, ImageDraw, ImageFont

    fonts = fonts or available_fonts()
    if fonts:
        font_path = fonts[int(rng.integers(0, len(fonts)))]
        font_size = int(rng.integers(max(12, height // 2), height - 4))
        try:
            font = ImageFont.truetype(font_path, font_size)
        except OSError:
            font = ImageFont.load_default()
    else:  # pragma: no cover - only on machines without any font
        font = ImageFont.load_default()

    # Background: container paint with a vertical corrugation pattern.
    base = float(rng.uniform(20, 200))
    canvas = np.full((height, width), base, dtype=np.float32)
    period = float(rng.uniform(6, 22))
    phase = np.linspace(0, width / period * 2 * np.pi, width)
    ripple = np.sin(phase) * float(rng.uniform(3, 22))
    canvas += ripple[None, :]

    background = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(background)
    text_colour = int(np.clip(base + rng.choice([-1, 1]) * rng.uniform(60, 200), 0, 255))
    text = " ".join([code[:4], code[4:10], code[10]])
    font, bbox = _fit_font(draw, text, font, font_size, width, height)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (width - text_width) / 2 + float(rng.uniform(-6, 6))
    y = (height - text_height) / 2 - bbox[1] + float(rng.uniform(-4, 4))
    draw.text((x, y), text, fill=text_colour, font=font)

    array = np.asarray(background, dtype=np.float32)
    if rng.random() < 0.5:
        # Uneven illumination, like a specular highlight.
        gradient = np.linspace(-1.0, 1.0, width)[None, :] * float(rng.uniform(0, 40))
        array += gradient
    array = np.clip(array, 0, 255).astype(np.uint8)
    return degrade(array, rng)


def _fit_font(
    draw: object,
    text: str,
    font: object,
    font_size: int,
    width: int,
    height: int,
) -> tuple[object, list[int]]:
    """Shrink *font* until the whole string fits inside the strip."""
    from PIL import ImageFont

    size = font_size
    for _ in range(8):
        try:
            bbox = list(draw.textbbox((0, 0), text, font=font))  # type: ignore[attr-defined]
        except AttributeError:  # pragma: no cover - very old Pillow
            return font, [0, 0, width - 4, height - 4]
        if bbox[2] - bbox[0] <= width - 4 and size > 10:
            break
        size = int(size * 0.9)
        try:
            font = ImageFont.truetype(font.path, size)  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            break
    return font, bbox


def degrade(image: npt.NDArray[np.uint8], rng: np.random.Generator) -> npt.NDArray[np.uint8]:
    """Apply photometric and geometric degradation to a synthetic strip."""
    import cv2

    out = image.astype(np.float32)
    height, width = out.shape
    if rng.random() < 0.6:
        angle = float(rng.uniform(-3.0, 3.0))
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        out = cv2.warpAffine(
            out, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    if rng.random() < 0.7:
        sigma = float(rng.uniform(0.0, 9.0))
        out = out + rng.normal(0.0, sigma, out.shape)
    if rng.random() < 0.5:
        size = int(rng.integers(3, 7)) | 1
        out = cv2.GaussianBlur(out, (size, size), 0)
    if rng.random() < 0.4:
        out = 255.0 * np.clip(out / 255.0, 0.0, 1.0) ** float(rng.uniform(0.7, 1.4))
    if rng.random() < 0.4:
        mean = float(out.mean())
        out = (out - mean) * float(rng.uniform(0.7, 1.3)) + mean
    return np.clip(out, 0, 255).astype(np.uint8)


def generate(
    count: int,
    rng: np.random.Generator | None = None,
    width: int = 320,
    height: int = 48,
) -> tuple[npt.NDArray[np.uint8], list[str]]:
    """Return ``(images, texts)`` with ``images`` shaped ``(N, 1, H, W)``."""
    generator = rng or np.random.default_rng(0)
    fonts = available_fonts()
    images = np.zeros((count, 1, height, width), dtype=np.uint8)
    texts: list[str] = []
    for index in range(count):
        code = random_code(generator)
        images[index, 0] = render_code(code, generator, width, height, fonts)
        texts.append(code)
    return images, texts
