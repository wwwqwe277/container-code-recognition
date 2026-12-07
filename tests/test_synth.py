"""Tests for the synthetic container-code renderer."""

from __future__ import annotations

import numpy as np

from ccr.charset import is_position_valid
from ccr.iso6346 import is_valid
from ccr.synth import available_fonts, degrade, generate, random_code, render_code


def test_random_code_is_a_valid_container_number() -> None:
    """Generated codes satisfy the ISO 6346 checksum and the position alphabets."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        code = random_code(rng)
        assert len(code) == 11
        assert is_position_valid(code)
        assert is_valid(code)


def test_available_fonts_are_existing_paths() -> None:
    """Every reported font exists on disk."""
    from pathlib import Path

    for font in available_fonts():
        assert Path(font).exists()


def test_render_code_shape_and_dtype() -> None:
    """A rendered strip has the requested geometry and is grayscale."""
    rng = np.random.default_rng(1)
    image = render_code("CSQU3054383", rng, width=320, height=48)
    assert image.shape == (48, 320)
    assert image.dtype == np.uint8


def test_render_code_without_fonts_falls_back() -> None:
    """An empty font list must not crash the renderer."""
    rng = np.random.default_rng(2)
    image = render_code("CSQU3054383", rng, 160, 32, fonts=[])
    assert image.shape == (32, 160)


def test_render_code_marks_the_canvas() -> None:
    """The text actually changes the image, i.e. it is not a flat background."""
    rng = np.random.default_rng(3)
    image = render_code("GLDU9758184", rng, 320, 48)
    assert int(image.std()) > 1


def test_degrade_preserves_geometry() -> None:
    """Degradation never changes the shape."""
    rng = np.random.default_rng(4)
    base = rng.integers(0, 255, size=(48, 320), dtype=np.uint8)
    out = degrade(base, rng)
    assert out.shape == base.shape
    assert out.dtype == np.uint8


def test_generate_returns_matching_counts() -> None:
    """``generate`` returns one image per code."""
    images, texts = generate(5, np.random.default_rng(5), width=160, height=32)
    assert images.shape == (5, 1, 32, 160)
    assert len(texts) == 5
    assert all(is_valid(text) for text in texts)


def test_generate_is_reproducible() -> None:
    """The same seed produces the same batch."""
    first, first_texts = generate(3, np.random.default_rng(7), 160, 32)
    second, second_texts = generate(3, np.random.default_rng(7), 160, 32)
    assert first_texts == second_texts
    assert np.array_equal(first, second)


def test_fit_font_shrinks_overwide_text() -> None:
    """A text wider than the strip is scaled down until it fits."""
    from PIL import Image, ImageDraw, ImageFont

    fonts = available_fonts()
    if not fonts:
        import pytest

        pytest.skip("no TrueType font available")
    canvas = Image.new("L", (320, 48), 0)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(fonts[0], 40)
    from ccr.synth import _fit_font

    fitted, bbox = _fit_font(draw, "CSQU 305438 3", font, 40, 320, 48)
    assert bbox[2] - bbox[0] <= 320 - 4
    assert fitted is not None
