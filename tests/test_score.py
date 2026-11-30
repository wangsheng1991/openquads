from __future__ import annotations

import pytest

from openquads.mesh import broken_mesh, quad_cube, quad_grid, tri_cube
from openquads.score import WEIGHTS, assess, composite


def test_weights_sum_to_one():
    assert pytest.approx(sum(WEIGHTS.values())) == 1.0


def test_triangle_mesh_scores_zero_on_topology_and_texture():
    scored = assess(tri_cube())
    assert scored["score"]["topology"] == 0.0
    assert scored["score"]["texture"] == 0.0


def test_quad_cube_scores_well():
    scored = assess(quad_cube())
    assert scored["score"]["topology"] == 100.0
    assert scored["score"]["geometry"] == 100.0
    assert scored["score"]["composite"] > 60


def test_broken_mesh_loses_geometry_points():
    assert assess(broken_mesh())["score"]["geometry"] < assess(quad_cube())["score"]["geometry"]


def test_grid_with_uvs_gets_texture_points():
    scored = assess(quad_grid(rows=4, cols=4))
    assert scored["score"]["texture"] > 90
    assert scored["score"]["composite"] > 80


def test_composite_is_the_weighted_sum():
    scores = {"topology": 100.0, "geometry": 100.0, "editability": 100.0, "texture": 100.0}
    assert composite(scores) == 100.0
    assert composite({name: 0.0 for name in WEIGHTS}) == 0.0
