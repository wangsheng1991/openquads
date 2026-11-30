from __future__ import annotations

from openquads.loops import strips, summarise
from openquads.mesh import quad_cube, quad_grid, tri_cube


def test_grid_strips_are_rows_plus_columns_and_none_close():
    stats = summarise(quad_grid(rows=4, cols=4))
    assert stats["strips"] == 8
    assert stats["strips_closed"] == 0
    assert stats["strip_face_coverage"] == 1.0
    assert stats["strip_length_mean"] == 4.0


def test_grid_strip_count_scales_with_the_grid():
    assert summarise(quad_grid(rows=3, cols=6))["strips"] == 9


def test_cube_strips_are_three_closed_rings_of_four_faces():
    found = strips(quad_cube())
    assert len(found) == 3
    assert all(strip.closed for strip in found)
    assert sorted(len(strip.faces) for strip in found) == [4, 4, 4]


def test_triangle_mesh_has_no_strips():
    stats = summarise(tri_cube())
    assert stats["strips"] == 0
    assert stats["strip_face_coverage"] == 0.0


def test_strip_does_not_run_through_a_triangle():
    from openquads.mesh import Mesh

    # Two quads joined edge-to-edge, with a triangle glued into a third edge.
    verts = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (2, 0, 0), (2, 1, 0),
        (1, -1, 0),
    ]
    faces = [(0, 1, 2, 3), (1, 4, 5, 2), (1, 0, 6)]
    found = strips(Mesh(vertices=verts, faces=faces))
    # The quad pair shares edge (1, 2) on one axis only, so exactly one strip spans
    # both faces; every other state dies on a border or on the triangle.
    assert sorted(len(strip.faces) for strip in found) == [1, 1, 2]
    spanning = next(strip for strip in found if len(strip.faces) == 2)
    assert spanning.closed is False
