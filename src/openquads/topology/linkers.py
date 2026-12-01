"""Linkers: from anchors to per-centroid candidate vertex lists.

Three arms, in increasing order of what they know:

``nearest``   the four closest points. The reference line, not a straw man: on a
              flat quad grid it is exactly right. It fails precisely where the
              design says it should — thin shells, close parts, anisotropy.
``solver``    surface-aware shortlist, then an exhaustive four-subset search
              scored by "the centroid is the mean of its own corners", plus
              normal agreement and out-of-plane offset. Pure geometry, no
              training, and the strongest honest baseline here.
``link_with_scorer``  a learned scorer over the five pair features; the training
              code lives in scripts/train_linker.py and knows nothing else.

Both baselines are deliberately strong. If a learned linker cannot beat them the
anchor representation, not the model, is the problem — which is what this
experiment exists to find out.
"""

from __future__ import annotations

import itertools
import math
from typing import Callable, Sequence

from .anchors import Anchors, Vec3
from .features import pair_features, shortlist

# Fixed once, at perfect-anchor level, and then left alone: tuning per noise level
# would fit the rig instead of testing it. See docs/G2-DECODER.md for the sweep.
W_MEAN = 4.0
W_SPREAD = 1.0
W_NORMAL = 2.0
W_PLANE = 1.0
# Prefer nearer corners when the geometry is equally plausible. Without it a dense
# regular grid is ambiguous — many four-subsets average to the same centroid — and
# the solver loses 5% of a 2,025-face grid to look-alike quads. At 0.5 that grid is
# exact and the noisy corpus is unchanged; at 1.0 it costs 2% recall under noise.
W_DIST = 0.5


def nearest(anchors: Anchors, k: int = 4) -> list[list[int]]:
    """Baseline: the `k` closest points to each centroid, in distance order."""
    return [[index for index, _ in shortlist(anchors, ci, k)] for ci in range(len(anchors.centroids))]


def shortlisted(
    anchors: Anchors, width: int = 12, surface: bool = False
) -> list[tuple[list[tuple[int, float]], list[list[float]]]]:
    """Per centroid: the shortlist and the feature row for every candidate.

    `surface=True` swaps the distance shortlist for the normal-filtered one. That
    single argument is the difference between a learned scorer that cannot see the
    far corners of a big face and one that can.
    """
    out = []
    for ci in range(len(anchors.centroids)):
        neighbours = (
            surface_shortlist(anchors, ci, width)
            if surface
            else shortlist(anchors, ci, width)
        )
        rows = [
            pair_features(anchors, ci, index, neighbours) for index, _ in neighbours
        ]
        out.append((neighbours, rows))
    return out


Scorer = Callable[[Sequence[Sequence[float]]], Sequence[float]]


def link_with_scorer(
    anchors: Anchors, scorer: Scorer, k: int = 4, width: int = 12, surface: bool = False
) -> list[list[int]]:
    """Score each shortlisted candidate and keep the best `k` per centroid."""
    candidates: list[list[int]] = []
    for neighbours, rows in shortlisted(anchors, width, surface=surface):
        if not neighbours:
            candidates.append([])
            continue
        scores = list(scorer(rows))
        order = sorted(
            range(len(neighbours)), key=lambda i: scores[i], reverse=True
        )[:k]
        candidates.append([neighbours[i][0] for i in order])
    return candidates


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def surface_shortlist(
    anchors: Anchors,
    centroid_index: int,
    width: int = 8,
    min_cos: float = 0.3,
) -> list[tuple[int, float]]:
    """The nearest points that also face the way the centroid faces.

    This is the fix for the close-parts failure. On the face of a big box next to
    a small one, the true corners are 0.7 away and the small box's corners are
    0.07 away, so no distance-ordered shortlist of eight can contain the answer;
    but the small box's corners point the other way, and filtering on that first
    puts the right four points back in front.

    When too few points agree (a crease, an inverted normal) it falls back to the
    plain distance shortlist rather than returning an empty candidate set.
    """
    c = anchors.centroids[centroid_index]
    n_c = anchors.centroid_normals[centroid_index]
    scored: list[tuple[int, float, float]] = []
    for index, point in enumerate(anchors.points):
        scored.append((index, math.dist(c, point), _dot(anchors.point_normals[index], n_c)))
    aligned = sorted(
        ((index, distance) for index, distance, cos in scored if cos >= min_cos),
        key=lambda item: item[1],
    )
    if len(aligned) < width:
        aligned = sorted(((index, distance) for index, distance, _ in scored), key=lambda item: item[1])
    return aligned[:width]


def _subset_score(anchors: Anchors, centroid_index: int, chosen, scale: float) -> float:
    c = anchors.centroids[centroid_index]
    n_c = anchors.centroid_normals[centroid_index]
    k = len(chosen)
    points = [anchors.points[index] for index, _ in chosen]
    mean = tuple(sum(p[axis] for p in points) / k for axis in range(3))
    mean_dev = math.dist(mean, c) / scale
    distances = [distance for _, distance in chosen]
    average = sum(distances) / k
    spread = (sum((d - average) ** 2 for d in distances) / k) ** 0.5 / scale
    cos = sum(_dot(anchors.point_normals[index], n_c) for index, _ in chosen) / k
    plane = 0.0
    for index, _ in chosen:
        point = anchors.points[index]
        offset = (point[0] - c[0], point[1] - c[1], point[2] - c[2])
        plane += abs(_dot(offset, n_c)) / scale
    plane /= k
    return -(
        W_MEAN * mean_dev
        + W_SPREAD * spread
        + W_NORMAL * (1.0 - cos)
        + W_PLANE * plane
        + W_DIST * average / scale
    )


def solver(anchors: Anchors, k: int = 4, width: int = 12) -> list[list[int]]:
    """Exhaustive subset search over a surface-aware shortlist.

    A centroid is the mean of its own corners, so the decoder can check its answer
    against its input. That single constraint is what separates the two sheets of
    a thin shell, where proximity alone is hopeless.

    `width` is the one tuned constant. On the synthetic rig 8 and 12 are
    indistinguishable; on real quad layouts 8 is too narrow — 8.8% of a
    13,764-face artist mesh has true corners outside it, and moving to 12 recovers
    most of them. 16 costs three times the search and is slightly worse on the
    same mesh. `C(12,4) = 495` subsets per face.
    """
    candidates: list[list[int]] = []
    for ci in range(len(anchors.centroids)):
        neighbours = surface_shortlist(anchors, ci, width)
        if len(neighbours) <= k:
            candidates.append([index for index, _ in neighbours])
            continue
        scale = (sum(distance for _, distance in neighbours) / len(neighbours)) or 1e-9
        best: tuple[float, list[int]] | None = None
        for combo in itertools.combinations(neighbours, k):
            score = _subset_score(anchors, ci, combo, scale)
            if best is None or score > best[0]:
                best = (score, [index for index, _ in combo])
        candidates.append(best[1] if best else [])
    return candidates
