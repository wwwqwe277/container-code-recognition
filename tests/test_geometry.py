"""Tests for the polygon geometry helpers."""

from __future__ import annotations

import numpy as np
import pytest

from ccr import geometry


def test_order_quad_is_permutation_invariant() -> None:
    """Any vertex order yields the same canonical quad."""
    quad = np.array([[10.0, 10.0], [110.0, 10.0], [110.0, 30.0], [10.0, 30.0]])
    reference = geometry.order_quad(quad)
    for permutation in (
        [0, 1, 2, 3],
        [1, 2, 3, 0],
        [2, 0, 3, 1],
        [3, 2, 1, 0],
    ):
        ordered = geometry.order_quad(quad[permutation])
        assert np.allclose(ordered, reference)


def test_order_quad_starts_at_the_top_left_corner(rect: np.ndarray) -> None:
    """The first corner is the one with the smallest x + y."""
    ordered = geometry.order_quad(rect[::-1])
    assert np.allclose(ordered[0], [10.0, 10.0])
    assert np.allclose(ordered[2], [110.0, 30.0])


def test_reduce_to_quad_handles_long_polygons() -> None:
    """Dense text-line outlines are snapped to a rotated rectangle."""
    outline = np.array(
        [
            [0.0, 0.0],
            [50.0, 1.0],
            [100.0, 2.0],
            [100.0, 22.0],
            [50.0, 21.0],
            [0.0, 20.0],
        ]
    )
    quad = geometry.reduce_to_quad(outline)
    assert quad.shape == (4, 2)
    width, height = geometry.quad_side_lengths(quad)
    assert width == pytest.approx(100.0, abs=2.0)
    assert height == pytest.approx(21.0, abs=2.0)


def test_reduce_to_quad_of_collinear_points_falls_back_to_a_box() -> None:
    """Degenerate input still produces four corners."""
    quad = geometry.reduce_to_quad(np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]))
    assert quad.shape == (4, 2)


def test_convex_hull_drops_interior_points() -> None:
    """An interior point does not appear on the hull."""
    points = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [5.0, 5.0]])
    hull = geometry.convex_hull(points)
    assert len(hull) == 4


def test_convex_hull_needs_three_points() -> None:
    """Two points are returned as-is."""
    hull = geometry.convex_hull(np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]]))
    assert len(hull) <= 2


def test_polygon_area(rect: np.ndarray) -> None:
    """Shoelace area of a 100x20 rectangle is 2000."""
    assert geometry.polygon_area(rect) == pytest.approx(2000.0)


def test_polygon_iou_identity(rect: np.ndarray) -> None:
    """A shape has IoU 1 with itself."""
    assert geometry.polygon_iou(rect, rect) == pytest.approx(1.0)


def test_polygon_iou_half_overlap(rect: np.ndarray) -> None:
    """Shifting by half the width gives an IoU of 1/3."""
    shifted = rect + np.array([50.0, 0.0])
    assert geometry.polygon_iou(rect, shifted) == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_polygon_iou_disjoint(rect: np.ndarray) -> None:
    """Non-overlapping shapes score zero."""
    shifted = rect + np.array([500.0, 500.0])
    assert geometry.polygon_iou(rect, shifted) == 0.0


def test_polygon_iou_is_symmetric(rect: np.ndarray) -> None:
    """IoU does not depend on argument order."""
    other = rect + np.array([7.0, -4.0])
    assert geometry.polygon_iou(rect, other) == pytest.approx(geometry.polygon_iou(other, rect))


def test_polygon_iou_accepts_polygons(rect: np.ndarray) -> None:
    """Non-quad input is hulled before clipping."""
    poly = np.array([[10.0, 10.0], [110.0, 12.0], [108.0, 30.0], [12.0, 28.0], [60.0, 20.0]])
    assert 0.8 < geometry.polygon_iou(rect, poly) <= 1.0


def test_quad_aspect(rect: np.ndarray) -> None:
    """A 100x20 rectangle has an aspect ratio of five."""
    assert geometry.quad_aspect(rect) == pytest.approx(5.0)


def test_expand_quad(rect: np.ndarray) -> None:
    """Expanding by ten percent grows the area by about 21 percent."""
    grown = geometry.expand_quad(rect, 0.1)
    assert geometry.polygon_area(grown) == pytest.approx(2000.0 * 1.21, rel=1e-6)


def test_quad_bounds(rect: np.ndarray) -> None:
    """Bounds are the axis-aligned extremes."""
    assert geometry.quad_bounds(rect) == pytest.approx((10.0, 10.0, 110.0, 30.0))


def test_rotate_quad_maps_corners_into_the_rotated_frame(rect: np.ndarray) -> None:
    """A quarter turn keeps the quad inside the rotated image."""
    rotated = geometry.rotate_quad(rect, 1, height=480, width=640)
    assert rotated[:, 1].min() >= 0
    assert rotated[:, 0].max() <= 480


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_rotate_quad_preserves_area(rect: np.ndarray, turns: int) -> None:
    """Rotation keeps the quadrilateral congruent."""
    rotated = geometry.rotate_quad(rect, turns, height=480, width=640)
    assert geometry.polygon_area(rotated) == pytest.approx(geometry.polygon_area(rect))


def test_reading_order_sorts_rows_then_columns() -> None:
    """Two rows are ordered top-to-bottom, then left-to-right."""
    boxes = [
        np.array([[100.0, 100.0], [140.0, 100.0], [140.0, 120.0], [100.0, 120.0]]),
        np.array([[10.0, 10.0], [50.0, 10.0], [50.0, 30.0], [10.0, 30.0]]),
        np.array([[60.0, 10.0], [100.0, 10.0], [100.0, 30.0], [60.0, 30.0]]),
    ]
    assert geometry.reading_order(boxes, rows=2) == [1, 2, 0]


def test_reading_order_groups_by_vertical_overlap() -> None:
    """Two side-by-side regions form one row; a lower one becomes the next row."""
    left = np.array([[10.0, 10.0], [110.0, 10.0], [110.0, 30.0], [10.0, 30.0]])
    right = np.array([[200.0, 12.0], [300.0, 12.0], [300.0, 34.0], [200.0, 34.0]])
    lower = np.array([[10.0, 200.0], [110.0, 200.0], [110.0, 220.0], [10.0, 220.0]])
    assert geometry.reading_order([lower, right, left]) == [2, 1, 0]


def test_reading_order_single_row_when_requested() -> None:
    """``rows=1`` collapses everything into one left-to-right sweep."""
    upper = np.array([[10.0, 10.0], [110.0, 10.0], [110.0, 30.0], [10.0, 30.0]])
    lower = np.array([[10.0, 200.0], [110.0, 200.0], [110.0, 220.0], [10.0, 220.0]])
    assert geometry.reading_order([lower, upper], rows=1) == [1, 0]


def test_reading_order_of_empty_input() -> None:
    """No boxes means no order."""
    assert geometry.reading_order([]) == []


def test_as_points_rejects_bad_shapes() -> None:
    """A one dimensional array is not a polygon."""
    with pytest.raises(ValueError, match="2-D"):
        geometry.convex_hull(np.array([1.0, 2.0, 3.0]))
