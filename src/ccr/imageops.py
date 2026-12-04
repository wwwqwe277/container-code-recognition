"""Image IO and geometric image operations used by every stage.

The module keeps the heavy import of OpenCV inside the functions so that the
rest of ``ccr`` (and the unit tests) can run on a machine without OpenCV.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from .geometry import order_quad

ImageArray = npt.NDArray[np.uint8]


def load_rgb(path: str | Path) -> ImageArray:
    """Load an image as an RGB ``uint8`` array."""
    from PIL import Image

    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"), dtype=np.uint8).copy()


def warp_quad(
    image: ImageArray,
    quad: object,
    out_width: int,
    out_height: int,
    border: int = 0,
) -> ImageArray:
    """Perspective-warp the quadrilateral region into a ``out_width x out_height`` rect.

    ``border`` adds a uniform colour margin around the warped content which
    reproduces the padding the recogniser saw during training.
    """
    import cv2

    points = order_quad(quad)
    if border > 0:
        inner_w = max(1, out_width - 2 * border)
        inner_h = max(1, out_height - 2 * border)
    else:
        inner_w, inner_h = out_width, out_height
    dst = np.array(
        [[0, 0], [inner_w - 1, 0], [inner_w - 1, inner_h - 1], [0, inner_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(points.astype(np.float32), dst)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (inner_w, inner_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if border == 0:
        return np.ascontiguousarray(warped)
    canvas = np.full((out_height, out_width, image.shape[2]), 127, dtype=np.uint8)
    canvas[border : border + inner_h, border : border + inner_w] = warped
    return canvas


def rotate_image(image: ImageArray, k: int) -> ImageArray:
    """Rotate the image by ``k`` times 90 degrees counter-clockwise."""
    return np.ascontiguousarray(np.rot90(image, k=k)) if k % 4 else image


def rectify(image: ImageArray, quad: object, out_width: int, out_height: int) -> ImageArray:
    """Warp a text region into a canonical ``out_width x out_height`` strip.

    The long side of the region is mapped onto the horizontal axis of the output,
    so vertical container numbers come out reading left to right, and the strip is
    then stretched to exactly ``out_width x out_height``.  Normalising every
    region to the same box is deliberate: container numbers are monospaced and
    the ground-truth quads are tight, so the eleven characters land in
    approximately equal cells, which is exactly the layout the eleven-slot
    recogniser assumes.

    The remaining 0/180 degree ambiguity is resolved by the recogniser at
    inference time and stored in the training manifest.
    """
    points = order_quad(quad)
    horizontal, vertical = _edge_lengths(points)
    if vertical > horizontal:
        rotated = warp_quad(image, points, out_height, out_width)
        return np.ascontiguousarray(np.rot90(rotated, k=1))
    return warp_quad(image, points, out_width, out_height)


def _edge_lengths(quad: object) -> tuple[float, float]:
    """Return the (horizontal, vertical) side lengths of an ordered quad."""
    q = order_quad(quad)
    horizontal = max(float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[2] - q[3])))
    vertical = max(float(np.linalg.norm(q[3] - q[0])), float(np.linalg.norm(q[2] - q[1])))
    return horizontal, vertical


def _edge_lengths(quad: object) -> tuple[float, float]:
    """Return the (horizontal, vertical) side lengths of an ordered quad."""
    q = order_quad(quad)
    horizontal = max(float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[2] - q[3])))
    vertical = max(float(np.linalg.norm(q[3] - q[0])), float(np.linalg.norm(q[2] - q[1])))
    return horizontal, vertical


def resize_long_side(image: ImageArray, long_side: int) -> ImageArray:
    """Resize the image so its longer side equals *long_side*."""
    import cv2

    height, width = image.shape[:2]
    scale = long_side / max(height, width)
    if scale <= 0:
        return image
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return np.ascontiguousarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA))


def crop_bounds(image: ImageArray, quad: object, padding: float = 0.0) -> tuple[int, int, int, int]:
    """Return the integer crop bounds of *quad* expanded by *padding*."""
    q = order_quad(quad)
    height, width = image.shape[:2]
    x1 = max(0, int(np.floor(q[:, 0].min() - padding * (q[:, 0].max() - q[:, 0].min()))))
    y1 = max(0, int(np.floor(q[:, 1].min() - padding * (q[:, 1].max() - q[:, 1].min()))))
    x2 = min(width, int(np.ceil(q[:, 0].max() + padding * (q[:, 0].max() - q[:, 0].min()))))
    y2 = min(height, int(np.ceil(q[:, 1].max() + padding * (q[:, 1].max() - q[:, 1].min()))))
    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)
