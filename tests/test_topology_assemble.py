from __future__ import annotations

from openquads.mesh import Mesh, quad_cube
from openquads.metrics import measure
from openquads.topology.anchors import extract
from openquads.topology.assemble import assemble, is_simple, order_cycle, truth_candidates


def test_order_cycle_puts_a_square_in_ring_order():
    points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    # 0-1-3-2 is the self-crossing "bow tie" of these four points.
    order = order_cycle(points, (0, 1, 3, 2))
    assert is_simple(points, order)
    assert order in ((0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2))


def test_truth_candidates_rebuild_the_cube_exactly():
    cube = quad_cube()
    anchors = extract(cube)
    assembly = assemble(list(anchors.points), truth_candidates(anchors))
    assert assembly.built == 6
    assert assembly.rejected == {}
    assert assembly.winding_conflicts == 0
    assert {frozenset(f) for f in assembly.mesh.faces} == {frozenset(f) for f in cube.faces}
    counts = measure(assembly.mesh)["counts"]
    assert counts["shells_closed"] == 1
    assert counts["nonmanifold_edges"] == 0
    assert measure(assembly.mesh)["ratios"]["winding_consistency"] == 1.0


def test_duplicate_face_is_rejected():
    anchors = extract(quad_cube())
    same = list(anchors.truth[0])
    assembly = assemble(list(anchors.points), [same, same])
    assert assembly.built == 1
    assert assembly.rejected.get("duplicate_face") == 1


def test_third_face_on_one_edge_is_rejected():
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, -1, 0), (1, -1, 0), (0, 0, 1)]
    candidates = [
        [0, 1, 3, 2],
        [1, 0, 4, 5],
        [0, 1, 3, 6],  # reuses edge (0,1), which already has two faces
    ]
    assembly = assemble(points, candidates, max_edge_use=2)
    assert assembly.built == 2
    assert assembly.rejected.get("edge_overused") == 1


def test_collinear_corners_are_rejected_as_degenerate():
    points = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
    assembly = assemble(points, [[0, 1, 2, 3]])
    assert assembly.built == 0
    assert assembly.rejected.get("degenerate_area") == 1


def test_repeated_corner_is_reported_and_trimmed():
    points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    assembly = assemble(points, [[0, 1, 1, 2]])
    # Three distinct corners survive, so this becomes a triangle rather than a quad.
    assert assembly.built == 1
    assert len(assembly.mesh.faces[0]) == 3
    assert assembly.rejected.get("duplicate_corners") == 1


def test_orientation_flips_a_face_against_its_neighbour():
    cube = quad_cube()
    anchors = extract(cube)
    candidates = truth_candidates(anchors)
    candidates[0] = list(reversed(candidates[0]))  # feed one face backwards
    assembly = assemble(list(anchors.points), candidates)
    assert measure(assembly.mesh)["ratios"]["winding_consistency"] == 1.0
    assert assembly.winding_conflicts == 0
