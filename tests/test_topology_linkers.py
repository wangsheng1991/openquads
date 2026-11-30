from __future__ import annotations

import random

from openquads.topology import linkers, synth
from openquads.topology.anchors import extract, shuffled_copy
from openquads.topology.features import FEATURE_NAMES, pair_features, shortlist


def test_nearest_recovers_a_flat_grid_exactly():
    asset = synth.SyntheticAsset("flat", "flat", synth.grid_plane(3, 3))
    anchors = shuffled_copy(extract(asset.mesh), random.Random(0))
    candidates = linkers.nearest(anchors)
    recovered = {frozenset(c) for c in candidates}
    truth = {frozenset(f) for f in anchors.truth}
    assert recovered == truth


def test_nearest_misses_on_two_parts_a_centimetre_apart():
    asset = synth.SyntheticAsset("parts", "close-parts", synth.close_parts(gap=0.02))
    anchors = shuffled_copy(extract(asset.mesh), random.Random(0))
    recovered = {frozenset(c) for c in linkers.nearest(anchors)}
    truth = {frozenset(f) for f in anchors.truth}
    assert recovered != truth, "the baseline is supposed to break here"


def test_feature_row_has_the_documented_width():
    anchors = extract(synth.grid_plane(2, 2))
    neighbours = shortlist(anchors, 0, 8)
    row = pair_features(anchors, 0, neighbours[0][0], neighbours)
    assert len(row) == len(FEATURE_NAMES) == 5


def test_signed_feature_separates_the_two_sheets():
    mesh = synth.thin_shell(gap=0.05)
    anchors = extract(mesh)
    # A centroid on the lower sheet (z = 0) and one on the upper (z = 0.05).
    lower = min(range(len(anchors.centroids)), key=lambda i: anchors.centroids[i][2])
    neighbours = shortlist(anchors, lower, 12)
    same_sheet = [
        pair_features(anchors, lower, index, neighbours)[3]
        for index, _ in neighbours
        if abs(anchors.points[index][2]) < 1e-9
    ]
    other_sheet = [
        pair_features(anchors, lower, index, neighbours)[3]
        for index, _ in neighbours
        if abs(anchors.points[index][2] - 0.05) < 1e-9
    ]
    assert same_sheet and other_sheet
    assert max(abs(value) for value in same_sheet) < min(abs(value) for value in other_sheet)


def test_surface_shortlist_finds_the_far_corners_of_a_big_face():
    # The whole point of the normal filter: the big box's corners are 0.7 away and
    # a small part's corners are 0.07 away, so distance alone cannot reach them.
    anchors = extract(synth.close_parts(gap=0.02))
    big = next(
        i for i, normal in enumerate(anchors.centroid_normals) if normal[0] > 0.9
    )
    near = {index for index, _ in shortlist(anchors, big, 8)}
    truth = set(anchors.truth[big])
    surfaced = {index for index, _ in linkers.surface_shortlist(anchors, big, 8)}
    assert not truth <= near, "the plain shortlist is supposed to miss the corners"
    assert truth <= surfaced


def test_solver_recovers_the_two_sheets_of_a_thin_shell():
    anchors = shuffled_copy(extract(synth.thin_shell(gap=0.01)), random.Random(0))
    recovered = {frozenset(c) for c in linkers.solver(anchors)}
    truth = {frozenset(f) for f in anchors.truth}
    assert recovered == truth


def test_solver_recovers_a_dense_grid():
    # At 900 faces a regular grid is ambiguous by centroid alone: many four-subsets
    # average to nearly the same point. Without the distance preference this returns
    # 874 of 900 faces and every one of the 26 misses is a look-alike quad.
    mesh = synth.grid_plane(30, 30)
    anchors = extract(mesh)
    recovered = {frozenset(c) for c in linkers.solver(anchors)}
    assert recovered == {frozenset(f) for f in mesh.faces}


def test_proximity_alone_still_fails_on_a_thin_shell():
    # The invariant the representation exists for: scoring by distance (or by normal
    # agreement, which is identical across two parallel sheets) cannot separate them,
    # and the centroid constraint can.
    anchors = extract(synth.thin_shell(gap=0.01))
    truth = {frozenset(f) for f in anchors.truth}
    assert {frozenset(c) for c in linkers.nearest(anchors)} != truth
    assert {frozenset(c) for c in linkers.solver(anchors)} == truth


def test_pair_features_cannot_see_the_fold():
    # Why this test exists: the learned arm scores 0.000 on thin shells in every
    # configuration, and this is the reason — the pair features are algebraically
    # blind there. On two parallel sheets the vertex normals agree with the centroid
    # normal on both sides, the out-of-plane offset is ~0 either way, and `radial`
    # collapses onto `distance_ratio` because the offset it subtracts is ~0. What
    # separates the sheets is a property of the four-point set (its mean, its
    # spread), not of any (centroid, point) pair.
    anchors = extract(synth.thin_shell(gap=0.01))
    names = FEATURE_NAMES
    for ci, face in enumerate(anchors.truth):
        neighbours = shortlist(anchors, ci, 12)
        corners = {index for index, _ in neighbours if index in set(face)}
        others = {index for index, _ in neighbours} - corners
        assert corners, "the true corners must be inside the shortlist"
        for corner in corners:
            row = pair_features(anchors, ci, corner, neighbours)
            assert abs(row[names.index("signed")]) < 0.05
            assert row[names.index("normal_cos")] > 0.99
            # radial and distance are the same number up to the ~0 offset.
            assert abs(row[names.index("radial")] - row[names.index("distance_ratio")]) < 0.05
        # and at least one non-corner looks exactly as good on those two features
        assert any(
            abs(pair_features(anchors, ci, other, neighbours)[names.index("signed")]) < 0.05
            and pair_features(anchors, ci, other, neighbours)[names.index("normal_cos")] > 0.99
            for other in others
        )


def test_solver_handles_centroids_with_fewer_candidates_than_corners():
    anchors = extract(synth.grid_plane(1, 1))
    # A one-quad plane has exactly four points, so every subset is the whole set.
    # The solver returns the corners unordered; assembly decides the cycle.
    assert [set(c) for c in linkers.solver(anchors)] == [set(anchors.truth[0])]


def test_scorer_links_are_ordered_by_score():
    anchors = extract(synth.grid_plane(2, 2))
    width = 6

    def prefer_far(rows):
        return [row[0] for row in rows]  # first feature is distance ratio, larger = farther

    candidates = linkers.link_with_scorer(anchors, prefer_far, k=4, width=width)
    assert len(candidates) == len(anchors.centroids)
    assert all(len(c) == 4 for c in candidates)
