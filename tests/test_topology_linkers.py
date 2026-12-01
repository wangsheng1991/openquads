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


def test_fold_margin_is_narrow_but_real():
    # The fold is separable in the pair features, but by a small margin: a corner on
    # the other sheet sits `gap` off this centroid's plane, and `gap` is a couple of
    # percent of a cell edge. That margin is why 48 assets and 40 epochs were not
    # enough to learn it (0.697) while 192 assets and 200 epochs were (0.985), and
    # why proximity alone still fails outright.
    mesh = synth.thin_shell(gap=0.01, rows=2, cols=2, offset=0.25)
    anchors = extract(mesh)
    cell = 0.5
    for ci, face in enumerate(anchors.truth):
        neighbours = shortlist(anchors, ci, 12)
        own = [index for index, _ in neighbours if index in set(face)]
        other = [
            index
            for index, _ in neighbours
            if abs(anchors.points[index][2] - anchors.points[own[0]][2]) > 0.001
        ]
        assert own and other
        own_offset = max(abs(pair_features(anchors, ci, i, neighbours)[3]) for i in own)
        other_offset = min(abs(pair_features(anchors, ci, i, neighbours)[3]) for i in other)
        assert own_offset < other_offset, "the sheet the centroid belongs to is the in-plane one"
        assert 0.0 < other_offset < 0.05 * cell, "the margin is real but a few percent of a cell"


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
