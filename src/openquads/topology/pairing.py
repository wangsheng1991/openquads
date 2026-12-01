"""Triangle → quad-dominant conversion: the one quad layer a download can get today.

Every image-to-3D API ships triangles — glTF cannot carry a quad face, and the
arena census (docs/ARENA-BASELINE.md) confirms every file is triangles. The
decoder in ``linkers`` recovers a layout from *anchors*, which a generator has to
predict; it cannot invent them (see docs/QUAD-LAYER.md for the two experiments
that fail). This module takes the other road and converts what is already there:
pair an interior edge's two triangles into one quad when the pair is close to
flat, close to square and not self-intersecting, best pair first, and leave the
rest as triangles.

Deliberately not a remesher. It cannot change the face budget, it inherits the
input's geometry and its holes, and it makes no attempt to align edge loops
across the surface. What it does do is show, on a real vendor download, how much
of that download was already a quad mesh waiting for a diagonal to be removed —
76% of Hunyuan3D-2.1's pharaoh, 92.6% of a triangulated artist layout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..mesh import Mesh, Vec3
from .assemble import _area, is_simple


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(a: Vec3) -> Vec3:
    length = math.sqrt(_dot(a, a))
    if length <= 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / length, a[1] / length, a[2] / length)


@dataclass(frozen=True)
class Pairing:
    """The converted mesh plus the counts that decide whether it was worth it."""

    mesh: Mesh
    triangles_in: int
    candidates: int
    quads: int
    leftover: int

    @property
    def faces(self) -> int:
        return self.quads + self.leftover

    @property
    def quad_share(self) -> float:
        """Quads over the number of pairs that were available — 1.0 means all quads."""
        return (2 * self.quads / self.triangles_in) if self.triangles_in else 0.0

    @property
    def face_share(self) -> float:
        """Quads over output faces — a quad-dominant mesh wants this near 1."""
        return (self.quads / self.faces) if self.faces else 0.0


def _triangle_normal(points: list[Vec3], face: tuple[int, ...]) -> Vec3:
    a, b, c = (points[index] for index in face[:3])
    return _unit(_cross(_sub(b, a), _sub(c, a)))


def pair(
    mesh: Mesh,
    *,
    max_angle_cos: float = 0.5,
    max_planarity: float = 0.35,
    min_quality: float = 0.15,
) -> Pairing:
    """Greedy best-first pairing of triangles that share an edge.

    Every threshold is a statement about what one quad may look like:

    ``max_angle_cos``  the two triangles' normals must agree to within 60° — past
                       that the union folds, and a folded quad is worse than the
                       two triangles it replaced;
    ``max_planarity``  a corner may sit this far off the quad's plane, measured
                       against the square root of its area so the test does not
                       change meaning with mesh scale;
    ``min_quality``    shortest side over longest: a sliver is rejected even when
                       it is flat, because a sliver quad is what an artist spends
                       the afternoon fixing.

    Ordering is by score with the edge as the tie-break, so the result does not
    depend on dictionary order and two runs of the same file agree exactly.
    """
    points = list(mesh.vertices)
    triangles = [tuple(face[:3]) for face in mesh.faces if len(face) == 3]
    if not triangles:
        raise ValueError("pairing needs triangles; this mesh has none")
    normals = [_triangle_normal(points, face) for face in triangles]

    edge_owners: dict[tuple[int, int], list[int]] = {}
    for index, face in enumerate(triangles):
        for k in range(3):
            a, b = face[k], face[(k + 1) % 3]
            edge_owners.setdefault((min(a, b), max(a, b)), []).append(index)

    scored: list[tuple[float, tuple[int, int], tuple[int, int, int, int], int, int]] = []
    for edge, owners in edge_owners.items():
        if len(owners) != 2:
            continue
        left, right = owners
        cosine = _dot(normals[left], normals[right])
        if cosine < max_angle_cos:
            continue
        opposite_left = [v for v in triangles[left] if v not in edge]
        opposite_right = [v for v in triangles[right] if v not in edge]
        if len(opposite_left) != 1 or len(opposite_right) != 1:
            continue
        quad = (opposite_left[0], edge[0], opposite_right[0], edge[1])
        if len(set(quad)) != 4:
            continue

        # Cheap arithmetic first: a self-intersection test on every one of half a
        # million candidate edges is what makes a naive version take minutes.
        sides = [math.dist(points[quad[k]], points[quad[(k + 1) % 4]]) for k in range(4)]
        longest = max(sides)
        if longest <= 0:
            continue
        quality = min(sides) / longest
        if quality < min_quality:
            continue
        area = _area(points, quad)
        if area <= 1e-12:
            continue
        centre = tuple(sum(points[v][axis] for v in quad) / 4 for axis in range(3))
        plane = _unit(tuple(sum(normals[k][axis] for k in (left, right)) for axis in range(3)))
        offset = max(abs(_dot(_sub(points[v], centre), plane)) for v in quad)
        planarity = offset / math.sqrt(area)
        if planarity > max_planarity:
            continue
        if not is_simple(points, quad):
            continue
        scored.append((cosine - planarity - (1.0 - quality), edge, quad, left, right))

    scored.sort(key=lambda item: (-item[0], item[1]))
    used = [False] * len(triangles)
    quads: list[tuple[int, ...]] = []
    for _, _, quad, left, right in scored:
        if used[left] or used[right]:
            continue
        used[left] = used[right] = True
        quads.append(quad)
    leftover = [face for index, face in enumerate(triangles) if not used[index]]
    faces: list[tuple[int, ...]] = quads + leftover
    return Pairing(
        mesh=Mesh(vertices=points, faces=faces, source=mesh.source),
        triangles_in=len(triangles),
        candidates=len(scored),
        quads=len(quads),
        leftover=len(leftover),
    )
