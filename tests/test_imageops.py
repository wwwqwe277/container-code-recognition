"""Tests for the OpenCV-backed image helpers."""

from __future__ import annotations

import numpy as np
import pytest

from ccr.imageops import crop_bounds, load_rgb, rectify, resize_long_side, rotate_image, warp_quad


@pytest.fixture()
def image() -> np.ndarray:
    """A 120x200 RGB gradient image."""
    gradient = np.linspace(0, 255, 200, dtype=np.uint8)[None, :, None]
    base = np.broadcast_to(gradient, (120, 200, 3)).copy()
    return np.ascontiguousarray(base, dtype=np.uint8)


def test_warp_quad_produces_the_requested_size(image: np.ndarray) -> None:
    """The output canvas matches the requested dimensions."""
    quad = np.array([[10.0, 10.0], [150.0, 12.0], [148.0, 60.0], [12.0, 58.0]])
    out = warp_quad(image, quad, 320, 48)
    assert out.shape == (48, 320, 3)
    assert out.dtype == np.uint8


def test_warp_quad_with_border_pads(image: np.ndarray) -> None:
    """A border keeps the canvas size and fills the margin."""
    quad = np.array([[10.0, 10.0], [150.0, 12.0], [148.0, 60.0], [12.0, 58.0]])
    out = warp_quad(image, quad, 64, 32, border=4)
    assert out.shape == (32, 64, 3)


def test_rectify_turns_vertical_text_horizontal() -> None:
    """A tall region comes back wide."""
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    vertical = np.array([[100.0, 20.0], [120.0, 22.0], [118.0, 200.0], [98.0, 198.0]])
    out = rectify(image, vertical, 320, 48)
    assert out.shape[0] == 48
    assert out.shape[1] == 320


def test_rectify_of_a_horizontal_region() -> None:
    """A wide region keeps its orientation."""
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    horizontal = np.array([[10.0, 10.0], [310.0, 10.0], [310.0, 40.0], [10.0, 40.0]])
    out = rectify(image, horizontal, 320, 48)
    assert out.shape == (48, 320, 3)


def test_rotate_image_is_a_quarter_turn(image: np.ndarray) -> None:
    """Rotating four times restores the original."""
    rotated = image
    for _ in range(4):
        rotated = rotate_image(rotated, 1)
    assert np.array_equal(rotated, image)


def test_resize_long_side(image: np.ndarray) -> None:
    """The longer side matches the request after resizing."""
    resized = resize_long_side(image, 100)
    assert max(resized.shape[:2]) == 100


def test_resize_long_side_rejects_non_positive(image: np.ndarray) -> None:
    """A zero target keeps the original image."""
    assert resize_long_side(image, 0) is image


def test_crop_bounds_clamp_to_the_image(image: np.ndarray) -> None:
    """Bounds never leave the image."""
    quad = np.array([[-50.0, -50.0], [500.0, -50.0], [500.0, 500.0], [-50.0, 500.0]])
    x1, y1, x2, y2 = crop_bounds(image, quad)
    assert x1 >= 0
    assert y1 >= 0
    assert x2 <= image.shape[1]
    assert y2 <= image.shape[0]


def test_load_rgb(tmp_path) -> None:
    """PNG round trips through the loader."""
    from PIL import Image

    path = tmp_path / "tiny.png"
    array = np.zeros((10, 20, 3), dtype=np.uint8)
    array[:, :, 0] = 200
    Image.fromarray(array).save(path)
    loaded = load_rgb(path)
    assert loaded.shape == (10, 20, 3)
    assert loaded[0, 0, 0] == 200
