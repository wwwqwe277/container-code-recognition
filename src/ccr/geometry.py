"""Polygon geometry: convex hull, quad reduction, ordering, warping and IoU.

Ground-truth regions arrive as polygons with between 4 and 38 vertices, so the
module provides :func:`reduce_to_quad` which snaps an arbitrary text-line
polygon to the minimum-area rotated rectangle (rotating calipers over the convex
hull).  The canonical corner order used across the project is top-left,
top-right, bottom-right, bottom-left, matching the submission contract.

Everything here is plain ``numpy`` so the geometry can be unit tested without
OpenCV or PyTorch being importable.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _as_points(points: object) -> FloatArray:
    """Coerce *points* to an ``(N, 2)`` float array."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D point array, got shape {arr.shape}")
    if arr.shape[1] != 2:
        if arr.shape[0] == 2:
            arr = arr.T
        else:
            raise ValueError(f"cannot interpret {arr.shape} as points")
    if arr.shape[0] < 3:
        raise ValueError("need at least three points")
    return arr


def convex_hull(points: object) -> FloatArray:
    """Return the convex hull of *points* in counter-clockwise order."""
    pts = _as_points(points)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]
    unique = [sorted_pts[0]]
    for point in sorted_pts[1:]:
        if not np.allclose(point, unique[-1]):
            unique.append(point)
    if len(unique) < 3:
        return np.asarray(unique, dtype=np.float64)

    lower: list[FloatArray] = []
    for point in unique:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[FloatArray] = []
    for point in reversed(unique):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _cross(origin: FloatArray, a: FloatArray, b: FloatArray) -> float:
    """Return the 2-D cross product of ``a - origin`` and ``b - origin``."""
    return float((a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0]))


def reduce_to_quad(points: object) -> FloatArray:
    """Snap an arbitrary polygon to the minimum-area rotated rectangle.

    The four corners are returned in top-left, top-right, bottom-right,
    bottom-left order.  Exactly four points are returned for every input.
    """
    pts = _as_points(points)
    if pts.shape[0] == 4:
        return order_quad(pts)
    hull = convex_hull(pts)
    if len(hull) < 3:
        return order_quad(_axis_aligned_quad(pts))
    best_area = np.inf
    best_quad: FloatArray | None = None
    for i in range(len(hull)):
        edge = hull[(i + 1) % len(hull)] - hull[i]
        norm = float(np.linalg.norm(edge))
        if norm < 1e-9:
            continue
        u = edge / norm
        v = np.array([-u[1], u[0]])
        proj_u = hull @ u
        proj_v = hull @ v
        area = float((proj_u.max() - proj_u.min()) * (proj_v.max() - proj_v.min()))
        if area < best_area:
            best_area = area
            umin, umax = float(proj_u.min()), float(proj_u.max())
            vmin, vmax = float(proj_v.min()), float(proj_v.max())
            corners = [
                umin * u + vmin * v,
                umax * u + vmin * v,
                umax * u + vmax * v,
                umin * u + vmax * v,
            ]
            best_quad = np.asarray(corners, dtype=np.float64)
    if best_quad is None:
        return order_quad(_axis_aligned_quad(pts))
    return order_quad(best_quad)


def _axis_aligned_quad(points: FloatArray) -> FloatArray:
    """Return the axis-aligned bounding box of *points* as a quad."""
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)


def order_quad(points: object) -> FloatArray:
    """Return four corners ordered top-left, top-right, bottom-right, bottom-left.

    The ordering is derived purely from the geometry, so any input permutation
    or polygon vertex count yields the same canonical quad.
    """
    quad = _as_points(points)
    if quad.shape[0] != 4:
        quad = reduce_to_quad(quad)
    centre = quad.mean(axis=0)
    ang = np.arctan2(quad[:, 1] - centre[1], quad[:, 0] - centre[0])
    ordered = quad[np.argsort(ang)]
    start = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start, axis=0)
    return np.asarray(ordered, dtype=np.float64).reshape(4, 2)


def polygon_area(points: object) -> float:
    """Return the shoelace area of a polygon."""
    pts = _as_points(points)
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def _clip(subject: FloatArray, clipper: FloatArray) -> FloatArray:
    """Clip convex *subject* against convex counter-clockwise *clipper*."""
    output = subject
    n = len(clipper)
    for i in range(n):
        if output.size == 0:
            return np.zeros((0, 2))
        a = clipper[i]
        b = clipper[(i + 1) % n]
        edge = b - a
        source = output
        collected: list[FloatArray] = []
        prev = source[-1]
        prev_inside = _cross(a, b, prev) >= -1e-12
        for cur in source:
            cur_inside = _cross(a, b, cur) >= -1e-12
            if cur_inside:
                if not prev_inside:
                    collected.append(_line_intersect(prev, cur, a, edge))
                collected.append(cur)
            elif prev_inside:
                collected.append(_line_intersect(prev, cur, a, edge))
            prev = cur
            prev_inside = cur_inside
        output = np.asarray(collected, dtype=np.float64) if collected else np.zeros((0, 2))
    return output


def _line_intersect(
    p1: FloatArray, p2: FloatArray, origin: FloatArray, edge: FloatArray
) -> FloatArray:
    """Intersect segment ``p1-p2`` with the line through ``origin`` along *edge*.

    Solving ``p1 + t * (p2 - p1) = origin + s * edge`` for ``t`` and taking the
    cross product with ``edge`` on both sides gives
    ``t = (d1 x edge) / (edge x d2)`` with ``d1 = p1 - origin`` and
    ``d2 = p2 - p1``.
    """
    d1 = p1 - origin
    d2 = p2 - p1
    denom = float(edge[0] * d2[1] - edge[1] * d2[0])
    if abs(denom) < 1e-12:
        return p2
    numerator = float(d1[0] * edge[1] - d1[1] * edge[0])
    t = numerator / denom
    return p1 + t * d2


def polygon_iou(a: object, b: object) -> float:
    """Return the intersection-over-union of two text-line polygons.

    Both inputs are replaced by their convex hull before clipping; text-line
    outlines are convex up to a few pixels, so the hull changes the IoU by well
    below the 0.5 decision boundary while making the clip exact.
    """
    hull_a = convex_hull(a)
    hull_b = convex_hull(b)
    if len(hull_a) < 3 or len(hull_b) < 3:
        return 0.0
    inter = _clip(hull_a, hull_b)
    if len(inter) < 3:
        return 0.0
    area_inter = polygon_area(inter)
    area_union = polygon_area(hull_a) + polygon_area(hull_b) - area_inter
    if area_union <= 0:
        return 0.0
    return float(max(0.0, min(1.0, area_inter / area_union)))


def quad_side_lengths(quad: object) -> tuple[float, float]:
    """Return the long and short side lengths of the quad."""
    q = order_quad(_as_points(quad))
    horizontal = max(float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[2] - q[3])))
    vertical = max(float(np.linalg.norm(q[3] - q[0])), float(np.linalg.norm(q[2] - q[1])))
    return horizontal, vertical


def quad_aspect(quad: object) -> float:
    """Return the long/short side ratio of the quad."""
    w, h = quad_side_lengths(quad)
    return max(w, h) / max(min(w, h), 1e-6)


def expand_quad(quad: object, ratio: float) -> FloatArray:
    """Return the quad scaled by ``1 + ratio`` around its centroid."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    centre = q.mean(axis=0)
    return (q - centre) * (1.0 + ratio) + centre


def quad_bounds(quad: object) -> tuple[float, float, float, float]:
    """Return ``(x1, y1, x2, y2)`` axis-aligned bounds of the quad."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def rotate_quad(quad: object, k: int, height: int, width: int) -> FloatArray:
    """Rotate the quad by ``k`` right angles inside a ``height x width`` image."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    k %= 4
    if k == 0:
        return q.copy()
    if k == 1:
        return np.stack([height - 1 - q[:, 1], q[:, 0]], axis=1)
    if k == 2:
        return np.stack([width - 1 - q[:, 0], height - 1 - q[:, 1]], axis=1)
    return np.stack([q[:, 1], width - 1 - q[:, 0]], axis=1)


def reading_order(boxes: list[object], rows: int | None = None) -> list[int]:
    """Return indices of *boxes* ordered top-to-bottom, then left-to-right.

    Rows are formed by vertical overlap rather than by slicing the image into a
    fixed number of bands: two regions belong to the same row when their vertical
    extents overlap by at least half of the shorter one.  That adapts to frames
    with two containers side by side, with one above the other, or with three
    scattered regions, which a fixed band count cannot do.  ``rows`` is accepted
    for backwards compatibility and now only forces a single row when set to 1.
    """
    if not boxes:
        return []
    quads = [np.asarray(box, dtype=np.float64).reshape(4, 2) for box in boxes]
    tops = np.array([quad[:, 1].min() for quad in quads])
    bottoms = np.array([quad[:, 1].max() for quad in quads])
    lefts = np.array([quad[:, 0].min() for quad in quads])
    if rows == 1 or len(boxes) == 1:
        return [int(i) for i in np.lexsort((lefts, tops))]

    order = list(np.argsort(tops))
    groups: list[list[int]] = []
    current: list[int] = [int(order[0])]
    current_bottom = bottoms[current[0]]
    for index in order[1:]:
        index = int(index)
        overlap = min(current_bottom, bottoms[index]) - tops[index]
        shorter = min(current_bottom - tops[current[0]], bottoms[index] - tops[index])
        if shorter > 0 and overlap >= 0.5 * shorter:
            current.append(index)
            current_bottom = max(current_bottom, bottoms[index])
        else:
            groups.append(current)
            current = [index]
            current_bottom = bottoms[index]
    groups.append(current)

    ordered: list[int] = []
    for group in groups:
        ordered.extend(sorted(group, key=lambda i: lefts[i]))
    return ordered
