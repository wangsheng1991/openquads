from __future__ import annotations

from quadsmith.mesh import Mesh, broken_mesh, quad_cube, quad_grid, tri_cube
from quadsmith.metrics import build_edge_map, edge_loops, measure


def test_quad_cube_is_a_closed_manifold():
    m = measure(quad_cube())["counts"]
    assert m["vertices"] == 8
    assert m["faces"] == 6
    assert m["edges"] == 12
    assert m["boundary_edges"] == 0
    assert m["nonmanifold_edges"] == 0
    assert m["shells"] == 1
    assert m["shells_closed"] == 1


def test_quad_cube_euler_and_genus():
    g = measure(quad_cube())["geometry"]
    assert g["euler_characteristic"] == 2
    assert g["genus_total"] == 0


def test_quad_cube_ratios():
    r = measure(quad_cube())["ratios"]
    assert r["quad_ratio"] == 1.0
    assert r["winding_consistency"] == 1.0
    assert r["degenerate_ratio"] == 0.0
    assert r["nonplanar_quad_ratio"] == 0.0


def test_quad_grid_topology():
    m = measure(quad_grid(rows=4, cols=4))
    assert m["counts"]["vertices"] == 25
    assert m["counts"]["faces"] == 16
    assert m["counts"]["edges"] == 40
    assert m["counts"]["boundary_edges"] == 16
    assert m["geometry"]["euler_characteristic"] == 1  # a disc
    assert m["vertices"]["interior"] == 9
    assert m["vertices"]["boundary"] == 16
    assert m["ratios"]["irregular_interior_ratio"] == 0.0
    assert m["ratios"]["irregular_boundary_ratio"] == 0.0


def test_tri_cube_has_no_quads():
    m = measure(tri_cube())
    assert m["counts"]["quads"] == 0
    assert m["counts"]["triangles"] == 12
    assert m["ratios"]["quad_ratio"] == 0.0


def test_broken_mesh_reports_each_defect():
    m = measure(broken_mesh())
    assert m["counts"]["faces"] == 8
    assert m["ratios"]["duplicate_ratio"] > 0
    assert m["ratios"]["degenerate_ratio"] > 0
    # The face flipped in place breaks orientation on all four of its edges.
    assert m["ratios"]["winding_consistency"] < 1.0


def test_nonmanifold_edge_detected():
    # Three quads sharing the edge (0, 1).
    verts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, -1, 0), (1, -1, 0), (0, 0, 1)]
    faces = [(0, 1, 3, 2), (1, 0, 4, 5), (0, 1, 3, 6)]
    m = measure(Mesh(vertices=verts, faces=faces))
    assert m["counts"]["nonmanifold_edges"] == 1


def test_separate_shells_are_counted():
    a = quad_cube()
    offset = [(x + 5, y, z) for x, y, z in a.vertices]
    b_faces = [tuple(i + len(a.vertices) for i in face) for face in a.faces]
    both = Mesh(vertices=a.vertices + offset, faces=a.faces + b_faces)
    m = measure(both)
    assert m["counts"]["shells"] == 2
    assert m["counts"]["shells_closed"] == 2


def test_boundary_edges_group_into_one_loop_for_a_plane():
    chains = edge_loops(build_edge_map(quad_grid(rows=3, cols=3)))
    assert len(chains) == 1
    assert len(chains[0]) == 12  # 3x3 grid perimeter
