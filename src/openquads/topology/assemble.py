"""Face assembly: turning per-centroid vertex sets into a mesh that survives inspection.

A candidate face is only accepted when the four corners form a *simple* polygon
(no crossed edges), the polygon has area, the same vertex set is not already a
face, and no edge would end up with more than two faces. Everything rejected is
counted by reason, because "how it fails" is more diagnostic than "how often".

No normals are used to order the corners. For four points there are only three
cyclic orders; the correct one is the simple polygon with the largest area, and
that criterion keeps working when the surface is curved or the normal estimate is
wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..mesh import Mesh, Vec3


@dataclass
class Assembly:
    mesh: Mesh
    requested: int
    built: int
    rejected: dict[str, int] = field(default_factory=dict)
    winding_conflicts: int = 0

    @property
    def acceptance(self) -> float:
        return (self.built / self.requested) if self.requested else 0.0


def _area(points: list[Vec3], face: tuple[int, ...]) -> float:
    nx = ny = nz = 0.0
    n = len(face)
    for i in range(n):
        x1, y1, z1 = points[face[i]]
        x2, y2, z2 = points[face[(i + 1) % n]]
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    return 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)


def _closest_between_segments(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> tuple[float, float, float]:
    """Return (distance, s, t) for the closest points of segments ab and cd."""
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = d[0] - c[0], d[1] - c[1], d[2] - c[2]
    wx, wy, wz = a[0] - c[0], a[1] - c[1], a[2] - c[2]
    uu = ux * ux + uy * uy + uz * uz
    vv = vx * vx + vy * vy + vz * vz
    uv = ux * vx + uy * vy + uz * vz
    uw = ux * wx + uy * wy + uz * wz
    vw = vx * wx + vy * wy + vz * wz
    denom = uu * vv - uv * uv
    if denom > 1e-12:
        s = (uv * vw - vv * uw) / denom
    else:
        s = 0.0
    s = max(0.0, min(1.0, s))
    if vv > 1e-12:
        t = (uv * s + vw) / vv
    else:
        t = 0.0
    t = max(0.0, min(1.0, t))
    px, py, pz = a[0] + s * ux, a[1] + s * uy, a[2] + s * uz
    qx, qy, qz = c[0] + t * vx, c[1] + t * vy, c[2] + t * vz
    return (math.dist((px, py, pz), (qx, qy, qz)), s, t)


def is_simple(points: list[Vec3], face: tuple[int, ...]) -> bool:
    """True when no two non-adjacent edges cross."""
    n = len(face)
    if n < 4:
        return True
    scale = max(1e-9, _area(points, face) ** 0.5)
    for i in range(n):
        a, b = face[i], face[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # adjacent through the wrap-around
            distance, s, t = _closest_between_segments(
                points[a], points[b], points[face[j]], points[face[(j + 1) % n]]
            )
            if distance < 1e-6 * scale and 1e-6 < s < 1 - 1e-6 and 1e-6 < t < 1 - 1e-6:
                return False
    return True


def order_cycle(points: list[Vec3], corners: tuple[int, ...]) -> tuple[int, ...]:
    """Order 3 or 4 corners into the cyclic order that encloses the most area."""
    if len(corners) <= 3:
        return corners
    a, b, c, d = corners[:4]
    candidates = [(a, b, c, d), (a, b, d, c), (a, c, b, d)]
    best: tuple[int, ...] | None = None
    best_area = -1.0
    for order in candidates:
        if not is_simple(points, order):
            continue
        area = _area(points, order)
        if area > best_area:
            best_area = area
            best = order
    return best if best is not None else candidates[0]


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def assemble(
    points: list[Vec3],
    candidates: list[list[int]],
    *,
    max_edge_use: int = 2,
    allow_triangles: bool = True,
) -> Assembly:
    """Validate and build faces from per-centroid candidate vertex lists."""
    rejected = {
        "too_few_corners": 0,
        "duplicate_corners": 0,
        "degenerate_area": 0,
        "non_simple": 0,
        "duplicate_face": 0,
        "edge_overused": 0,
    }
    edge_use: dict[tuple[int, int], int] = {}
    seen: set[tuple[int, ...]] = set()
    faces: list[tuple[int, ...]] = []

    for corners in candidates:
        unique: list[int] = []
        for index in corners:
            if index not in unique:
                unique.append(index)
        if len(unique) < 3 or (len(unique) == 3 and not allow_triangles):
            rejected["too_few_corners"] += 1
            continue
        if len(unique) != len(corners):
            rejected["duplicate_corners"] += 1
        order = order_cycle(points, tuple(unique[:4]))
        if _area(points, order) <= 1e-12:
            rejected["degenerate_area"] += 1
            continue
        if not is_simple(points, order):
            rejected["non_simple"] += 1
            continue
        signature = tuple(sorted(order))
        if signature in seen:
            rejected["duplicate_face"] += 1
            continue
        keys = [_edge_key(order[i], order[(i + 1) % len(order)]) for i in range(len(order))]
        if any(edge_use.get(key, 0) >= max_edge_use for key in keys):
            rejected["edge_overused"] += 1
            continue
        for key in keys:
            edge_use[key] = edge_use.get(key, 0) + 1
        seen.add(signature)
        faces.append(order)

    oriented, conflicts = _orient(faces, edge_use)
    mesh = Mesh(vertices=list(points), faces=oriented)
    return Assembly(
        mesh=mesh,
        requested=len(candidates),
        built=len(oriented),
        rejected={k: v for k, v in rejected.items() if v},
        winding_conflicts=conflicts,
    )


def _direction(face: tuple[int, ...], key: tuple[int, int]) -> int:
    """+1 when `face` traverses the edge low→high, -1 when high→low, 0 if absent."""
    low, high = key
    n = len(face)
    for i in range(n):
        a, b = face[i], face[(i + 1) % n]
        if a == low and b == high:
            return 1
        if a == high and b == low:
            return -1
    return 0


def _orient(
    faces: list[tuple[int, ...]], edge_use: dict[tuple[int, int], int]
) -> tuple[list[tuple[int, ...]], int]:
    """Make neighbouring faces traverse shared edges in opposite directions.

    Reversing a face permutes its edge positions, so adjacency is tracked by face
    index and edge key only, and the traversal direction is read from the current
    winding each time. `winding_conflicts` counts edges that stay same-direction
    after the traversal, which is the honest measure of an unorientable piece.
    """
    if not faces:
        return [], 0
    adjacency: dict[tuple[int, int], list[int]] = {}
    for index, face in enumerate(faces):
        n = len(face)
        for i in range(n):
            adjacency.setdefault(_edge_key(face[i], face[(i + 1) % n]), []).append(index)

    flipped = [False] * len(faces)
    visited = [False] * len(faces)
    for start in range(len(faces)):
        if visited[start]:
            continue
        visited[start] = True
        queue = [start]
        while queue:
            current = queue.pop()
            n = len(faces[current])
            for i in range(n):
                key = _edge_key(faces[current][i], faces[current][(i + 1) % n])
                here = _direction(faces[current], key) * (-1 if flipped[current] else 1)
                for other in adjacency[key]:
                    if other == current or visited[other]:
                        continue
                    there = _direction(faces[other], key)
                    # `there * sign` must equal `-here`.
                    flipped[other] = there * -here < 0
                    visited[other] = True
                    queue.append(other)

    conflicts = 0
    for key, neighbours in adjacency.items():
        if len(neighbours) != 2:
            continue
        first, second = neighbours
        a = _direction(faces[first], key) * (-1 if flipped[first] else 1)
        b = _direction(faces[second], key) * (-1 if flipped[second] else 1)
        if a == b:
            conflicts += 1

    oriented = [
        tuple(reversed(face)) if flipped[index] else face
        for index, face in enumerate(faces)
    ]
    return oriented, conflicts


def truth_candidates(anchors) -> list[list[int]]:
    """The ground-truth linking, as a candidate list — the ceiling of the task."""
    return [list(face) for face in anchors.truth]
