from __future__ import annotations

import random

from openquads.mesh import quad_cube
from openquads.topology.anchors import extract, perturb, shuffled_copy


def test_extract_gives_one_centroid_per_face():
    cube = quad_cube()
    anchors = extract(cube)
    assert len(anchors.centroids) == len(cube.faces) == 6
    assert len(anchors.points) == 8
    assert anchors.face_budget == 6
    assert anchors.truth == tuple(cube.faces)


def test_centroid_is_the_mean_of_its_corners():
    # The cube's front face is at z = +0.5, centred on the axis.
    cube = quad_cube()
    anchors = extract(cube)
    front = next(
        i for i, face in enumerate(cube.faces) if all(cube.vertices[v][2] > 0 for v in face)
    )
    assert anchors.centroids[front] == (0.0, 0.0, 0.5)


def test_normals_are_unit_length_and_point_outward():
    cube = quad_cube()
    anchors = extract(cube)
    for normal in anchors.point_normals:
        assert abs(sum(c * c for c in normal) ** 0.5 - 1.0) < 1e-9
    # Vertex 6 is (+h, +h, +h), so its area-weighted normal points into that octant;
    # vertex 7 is (-h, +h, +h) and must point the other way on x.
    assert all(coordinate > 0 for coordinate in anchors.point_normals[6])
    assert anchors.point_normals[7][0] < 0 < anchors.point_normals[7][1]


def test_spurious_points_are_added_but_not_claimed():
    anchors = extract(quad_cube())
    rng = random.Random(0)
    noisy = perturb(anchors, rng, spurious=5)
    assert len(noisy.points) == len(anchors.points) + 5
    assert len(noisy.point_normals) == len(noisy.points)
    assert noisy.truth == anchors.truth  # geometry moved, topology unchanged


def test_many_spurious_points_keep_normals_aligned():
    # Regression: once kept_points grows past the original vertex count, jittering
    # an already-added spurious point used to index point_normals out of range.
    anchors = extract(quad_cube())
    noisy = perturb(anchors, random.Random(1), spurious=40)
    assert len(noisy.points) == len(anchors.points) + 40
    assert len(noisy.point_normals) == len(noisy.points)
    assert all(len(normal) == 3 for normal in noisy.point_normals)


def test_dropping_every_vertex_empties_the_truth():
    anchors = extract(quad_cube())
    rng = random.Random(0)
    empty = perturb(anchors, rng, drop_vertices=1.0)
    assert empty.points == ()
    assert empty.truth == ()


def test_partial_drop_removes_only_faces_that_lost_a_corner():
    anchors = extract(quad_cube())
    rng = random.Random(3)
    dropped = perturb(anchors, rng, drop_vertices=0.25)
    assert len(dropped.points) < len(anchors.points)
    # Every surviving truth face must only reference surviving points.
    for face in dropped.truth:
        for index in face:
            assert index < len(dropped.points)


def test_shuffle_keeps_the_truth_consistent():
    anchors = extract(quad_cube())
    shuffled = shuffled_copy(anchors, random.Random(2))
    assert sorted(shuffled.points) == sorted(anchors.points)
    # The face sets, as positions, must still be the same sets.
    before = {
        frozenset(anchors.points[i] for i in face) for face in anchors.truth
    }
    after = {
        frozenset(shuffled.points[i] for i in face) for face in shuffled.truth
    }
    assert before == after


def _two_face_anchors():
    from openquads.mesh import quad_grid

    from openquads.topology.anchors import extract

    return extract(quad_grid(rows=2, cols=2))


def test_vertices_only_noise_leaves_centroids_exact():
    import random

    from openquads.topology.anchors import perturb

    base = _two_face_anchors()
    moved = perturb(base, random.Random(0), sigma=0.05, target="vertices")
    assert moved.points != base.points
    assert moved.centroids == base.centroids


def test_centroids_only_noise_leaves_vertices_exact():
    import random

    from openquads.topology.anchors import perturb

    base = _two_face_anchors()
    moved = perturb(base, random.Random(0), sigma=0.05, target="centroids")
    assert moved.points == base.points
    assert moved.centroids != base.centroids


def test_unknown_noise_target_is_rejected():
    import random

    import pytest

    from openquads.topology.anchors import perturb

    with pytest.raises(ValueError):
        perturb(_two_face_anchors(), random.Random(0), sigma=0.01, target="normals")
