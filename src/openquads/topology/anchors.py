"""Anchors: the two point sets the decoder is given, and the ground truth it is not.

The G2 task is deliberately narrow. The model receives

* one point per low-poly **vertex**, with its normal,
* one point per **face centroid**, with the face normal,

with the order shuffled and the connectivity removed, plus a face budget equal to
the number of centroids. It must return which vertices form each face and in
which cyclic order.

Why centroids exist at all: "the four nearest points to a location" is a spatial
question, and on a folded cloth or two parts 2 cm apart the four nearest points
belong to two different surfaces. A centroid carries the surface claim that
proximity does not, which is what QuadLink (arXiv 2605.16813) exploits and what
the thin-shell category here is designed to test.

Everything in this module is pure Python and deterministic under a seed.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from ..mesh import Mesh, Vec3


@dataclass(frozen=True)
class Anchors:
    """The decoder's whole input, plus the ground truth kept for scoring."""

    points: tuple[Vec3, ...]
    point_normals: tuple[Vec3, ...]
    centroids: tuple[Vec3, ...]
    centroid_normals: tuple[Vec3, ...]
    truth: tuple[tuple[int, ...], ...]
    category: str = ""
    name: str = ""

    @property
    def face_budget(self) -> int:
        return len(self.centroids)


def _normalise(vector: Vec3) -> Vec3:
    length = math.sqrt(sum(c * c for c in vector))
    if length < 1e-12:
        return (0.0, 0.0, 0.0)
    return tuple(c / length for c in vector)  # type: ignore[return-value]


def _face_normal(points: list[Vec3], face: tuple[int, ...]) -> Vec3:
    nx = ny = nz = 0.0
    n = len(face)
    for i in range(n):
        x1, y1, z1 = points[face[i]]
        x2, y2, z2 = points[face[(i + 1) % n]]
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    return _normalise((nx, ny, nz))


def _vertex_normals(mesh: Mesh) -> tuple[Vec3, ...]:
    """Area-weighted vertex normals — cheap, and what a generator's mesh provides."""
    accum: list[list[float]] = [[0.0, 0.0, 0.0] for _ in mesh.vertices]
    for face in mesh.faces:
        normal = _face_normal(mesh.vertices, face)
        for index in face:
            for axis in range(3):
                accum[index][axis] += normal[axis]
    return tuple(_normalise(tuple(c for c in vec)) for vec in accum)


def extract(mesh: Mesh, category: str = "", name: str = "") -> Anchors:
    """Build perfect anchors from a ground-truth quad mesh."""
    centroids: list[Vec3] = []
    centroid_normals: list[Vec3] = []
    for face in mesh.faces:
        n = len(face)
        centroid = tuple(  # type: ignore[assignment]
            sum(mesh.vertices[i][axis] for i in face) / n for axis in range(3)
        )
        centroids.append(centroid)  # type: ignore[arg-type]
        centroid_normals.append(_face_normal(mesh.vertices, face))
    return Anchors(
        points=tuple(mesh.vertices),
        point_normals=_vertex_normals(mesh),
        centroids=tuple(centroids),
        centroid_normals=tuple(centroid_normals),
        truth=tuple(tuple(face) for face in mesh.faces),
        category=category,
        name=name,
    )


def _gauss(rng: random.Random, sigma: float) -> float:
    return rng.gauss(0.0, sigma) if sigma else 0.0


def perturb(
    anchors: Anchors,
    rng: random.Random,
    sigma: float = 0.0,
    spurious: int = 0,
    drop_vertices: float = 0.0,
    target: str = "both",
) -> Anchors:
    """Add positional noise, extra unrelated points, or remove vertices.

    A dropped vertex invalidates every face that used it; those faces are removed
    from the truth rather than scored as misses, because no linker could recover
    a face whose corners are not in the input.

    ``target`` says which half of the input carries the error, which is the
    question that decides where a training budget goes: a generator that places
    vertices badly and one that places centroids badly fail the same linker for
    different reasons. ``"both"`` perturbs vertices at ``sigma`` and centroids at
    half of it — a centroid is an average of four corners, so it inherits a
    smaller error than the corners themselves. ``"vertices"`` and ``"centroids"``
    leave the other half exact.
    """
    if target not in {"both", "vertices", "centroids"}:
        raise ValueError(f"unknown noise target {target!r}")
    point_sigma = sigma if target in {"both", "vertices"} else 0.0
    if target == "both":
        centroid_sigma = sigma * 0.5
    elif target == "centroids":
        centroid_sigma = sigma
    else:
        centroid_sigma = 0.0
    points = [
        (
            p[0] + _gauss(rng, point_sigma),
            p[1] + _gauss(rng, point_sigma),
            p[2] + _gauss(rng, point_sigma),
        )
        for p in anchors.points
    ]
    centroids = [
        (
            c[0] + _gauss(rng, centroid_sigma),
            c[1] + _gauss(rng, centroid_sigma),
            c[2] + _gauss(rng, centroid_sigma),
        )
        for c in anchors.centroids
    ]

    keep = [True] * len(points)
    if drop_vertices > 0:
        for index in range(len(points)):
            if rng.random() < drop_vertices:
                keep[index] = False
    remap: dict[int, int] = {}
    kept_points: list[Vec3] = []
    kept_normals: list[Vec3] = []
    for index, point in enumerate(points):
        if keep[index]:
            remap[index] = len(kept_points)
            kept_points.append(point)
            kept_normals.append(anchors.point_normals[index])
    truth: list[tuple[int, ...]] = []
    for face in anchors.truth:
        if all(index in remap for index in face):
            truth.append(tuple(remap[index] for index in face))

    for _ in range(spurious):
        # Jitter an existing point rather than inventing a location: a spurious
        # point that is obviously wrong teaches the model nothing.
        source = rng.randrange(len(kept_points))
        base = kept_points[source]
        kept_points.append(
            (
                base[0] + rng.gauss(0, 0.02),
                base[1] + rng.gauss(0, 0.02),
                base[2] + rng.gauss(0, 0.02),
            )
        )
        kept_normals.append(kept_normals[source])

    return replace(
        anchors,
        points=tuple(kept_points),
        point_normals=tuple(kept_normals),
        centroids=tuple(centroids),
        truth=tuple(truth),
    )


def shuffled_copy(anchors: Anchors, rng: random.Random) -> Anchors:
    """Shuffle point order so a linker cannot rely on export order."""
    order = list(range(len(anchors.points)))
    rng.shuffle(order)
    inverse = {old: new for new, old in enumerate(order)}
    return replace(
        anchors,
        points=tuple(anchors.points[i] for i in order),
        point_normals=tuple(anchors.point_normals[i] for i in order),
        truth=tuple(tuple(inverse[i] for i in face) for face in anchors.truth),
    )
