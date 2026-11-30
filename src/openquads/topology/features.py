"""Pair features: the only evidence the linker sees.

The feature set is deliberately small, normalised by the local shortlist scale so
it transfers across asset sizes, and physical. The two that matter are

* `normal_cos` — the vertex normal against the centroid normal, which is what
  separates the two sides of a thin shell;
* `signed` — the point's offset from the centroid's tangent plane, signed and
  scaled, which says "this point is on the surface this centroid claims, or a
  centimetre off it".

If a learned linker cannot beat "take the four nearest points" with these
features available, the anchor representation is wrong and a larger model will
not fix it — that is the experiment's whole purpose.
"""

from __future__ import annotations

import math

from .anchors import Anchors, Vec3

FEATURE_NAMES = ("distance_ratio", "rank", "normal_cos", "signed", "radial")


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def shortlist(anchors: Anchors, centroid_index: int, k: int = 12) -> list[tuple[int, float]]:
    """The `k` nearest points to one centroid, as (point index, distance)."""
    c = anchors.centroids[centroid_index]
    scored = [(index, math.dist(c, point)) for index, point in enumerate(anchors.points)]
    scored.sort(key=lambda item: item[1])
    return scored[:k]


def pair_features(
    anchors: Anchors,
    centroid_index: int,
    point_index: int,
    neighbours: list[tuple[int, float]],
) -> list[float]:
    """Five scale-normalised numbers describing one (centroid, point) pair."""
    c = anchors.centroids[centroid_index]
    n_c = anchors.centroid_normals[centroid_index]
    p = anchors.points[point_index]
    n_v = anchors.point_normals[point_index]

    distances = [d for _, d in neighbours]
    scale = (sum(distances) / len(distances)) if distances else 1.0
    scale = scale or 1e-9

    distance = math.dist(c, p)
    rank = next(
        (position for position, (index, _) in enumerate(neighbours) if index == point_index),
        len(neighbours),
    )
    rank01 = rank / max(1, len(neighbours) - 1)
    offset = (p[0] - c[0], p[1] - c[1], p[2] - c[2])
    signed = _dot(offset, n_c)
    radial = math.sqrt(max(0.0, distance * distance - signed * signed))
    return [
        distance / scale,
        rank01,
        _dot(n_v, n_c),
        signed / scale,
        radial / scale,
    ]
