from __future__ import annotations

from openquads.mesh import Mesh, quad_cube, quad_grid
from openquads.uv import measure


def test_mesh_without_uvs_reports_absent():
    stats = measure(quad_cube())
    assert stats["present"] is False
    assert stats["coverage"] == 0.0


def test_planar_grid_fills_the_atlas():
    stats = measure(quad_grid(rows=4, cols=4))
    assert stats["present"] is True
    assert stats["coverage"] > 0.95
    assert stats["texel_density_cv"] < 0.01  # uniform quads => uniform density
    assert stats["out_of_range_ratio"] == 0.0


def test_half_atlas_reports_about_half():
    grid = quad_grid(rows=2, cols=2)
    # Squeeze the UVs into the lower-left quadrant: a quarter of the atlas.
    shrunk = [(u / 2, v / 2) for u, v in grid.uvs]
    stats = measure(Mesh(vertices=grid.vertices, faces=grid.faces, uvs=shrunk, face_uvs=grid.face_uvs))
    assert 0.2 < stats["coverage"] < 0.3


def test_collapsed_uv_face_is_reported():
    # All four corners of the only face map to one point.
    mesh = Mesh(
        vertices=[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
        faces=[(0, 1, 2, 3)],
        uvs=[(0.5, 0.5)] * 4,
        face_uvs=[(0, 1, 2, 3)],
    )
    stats = measure(mesh)
    assert stats["collapsed_ratio"] == 1.0
    assert stats["coverage"] == 0.0
