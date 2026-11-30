"""Topology and geometry measurements for a :class:`~openquads.mesh.Mesh`.

Every number here is deterministic and needs no ground-truth asset, no GPU and
no renderer, which is what makes the comparison harness reproducible on a laptop
and usable in CI. Definitions and thresholds live in docs/BENCHMARK.md; this
module is their only implementation.

Naming note: a *shell* is an edge-connected group of faces, so a mesh exported
as two touching-but-unwelded parts counts as two shells and reports the seams an
artist would have to weld.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import sqrt
from typing import Iterable

from .mesh import Mesh, Vec3

# A quad is called non-planar when a corner sits further from the best-fit plane
# than this fraction of sqrt(face area). 2% is a shading-visible deviation in
# Blender's default smooth-by-angle setup; the constant is public so a report can
# restate it.
PLANARITY_TOLERANCE = 0.02


@dataclass(frozen=True)
class EdgeUse:
    face: int
    forward: bool  # True when the face traverses (low, high) in that order


def _newell(face: tuple[int, ...], verts: list[Vec3]) -> tuple[Vec3, float]:
    """Face normal (unnormalised) and area by Newell's method; robust to n-gons."""
    nx = ny = nz = 0.0
    n = len(face)
    for i in range(n):
        x1, y1, z1 = verts[face[i]]
        x2, y2, z2 = verts[face[(i + 1) % n]]
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    return (nx, ny, nz), 0.5 * sqrt(nx * nx + ny * ny + nz * nz)


def _centroid(face: tuple[int, ...], verts: list[Vec3]) -> Vec3:
    n = len(face)
    sx = sum(verts[i][0] for i in face) / n
    sy = sum(verts[i][1] for i in face) / n
    sz = sum(verts[i][2] for i in face) / n
    return (sx, sy, sz)


def build_edge_map(mesh: Mesh) -> dict[tuple[int, int], list[EdgeUse]]:
    """Map each undirected edge to the faces that use it, with traversal direction."""
    edges: dict[tuple[int, int], list[EdgeUse]] = defaultdict(list)
    for face_index, a, b in mesh.face_vertex_pairs():
        key = (a, b) if a < b else (b, a)
        edges[key].append(EdgeUse(face=face_index, forward=a < b))
    return dict(edges)


def _components(face_count: int, edges: dict[tuple[int, int], list[EdgeUse]]) -> list[list[int]]:
    parent = list(range(face_count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for uses in edges.values():
        first = uses[0].face
        for other in uses[1:]:
            union(first, other.face)

    groups: dict[int, list[int]] = defaultdict(list)
    for face in range(face_count):
        groups[find(face)].append(face)
    return list(groups.values())


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "cv": 0.0}
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    sd = sqrt(variance)
    return {
        "mean": mean,
        "min": min(values),
        "max": max(values),
        "cv": (sd / mean) if mean else 0.0,
    }


def measure(mesh: Mesh) -> dict:
    """Return every measurement the scorecard needs, as plain JSON-able data."""
    verts = mesh.vertices
    faces = mesh.faces
    edges = build_edge_map(mesh)

    sizes = Counter(len(face) for face in faces)
    referenced = mesh.referenced_vertices()
    boundary_edges = [key for key, uses in edges.items() if len(uses) == 1]
    nonmanifold_edges = [key for key, uses in edges.items() if len(uses) > 2]

    # Winding: two faces sharing an edge are consistently oriented when they
    # traverse it in opposite directions.
    paired = [uses for uses in edges.values() if len(uses) == 2]
    consistent = sum(1 for uses in paired if uses[0].forward != uses[1].forward)
    winding_consistency = (consistent / len(paired)) if paired else 1.0

    degenerate: list[int] = []
    duplicate: list[int] = []
    seen: set[tuple[int, ...]] = set()
    face_areas: list[float] = []
    nonplanar = 0
    quad_faces = 0
    for index, face in enumerate(faces):
        normal, area = _newell(face, verts)
        face_areas.append(area)
        key = tuple(sorted(face))
        if key in seen:
            duplicate.append(index)
        else:
            seen.add(key)
        repeated = len(set(face)) != len(face)
        if repeated or area <= 1e-12:
            degenerate.append(index)
            continue
        if len(face) == 4:
            quad_faces += 1
            cx, cy, cz = _centroid(face, verts)
            length = sqrt(sum(c * c for c in normal)) or 1.0
            nx, ny, nz = (c / length for c in normal)
            deviation = max(
                abs((verts[v][0] - cx) * nx + (verts[v][1] - cy) * ny + (verts[v][2] - cz) * nz)
                for v in face
            )
            scale = sqrt(area) or 1.0
            if deviation / scale > PLANARITY_TOLERANCE:
                nonplanar += 1

    # Vertex valence and the quadrilateral "regular vertex" convention: valence 4
    # inside, 2 or 3 on the boundary.
    valence: Counter[int] = Counter()
    for a, b in edges:
        valence[a] += 1
        valence[b] += 1
    boundary_vertices = {v for edge in boundary_edges for v in edge}
    interior = [v for v in referenced if v not in boundary_vertices]
    irregular_interior = [v for v in interior if valence[v] != 4]
    irregular_boundary = [
        v for v in boundary_vertices if valence[v] not in (2, 3)
    ]

    # Shells, and genus for the closed ones.
    shells = _components(len(faces), edges)
    closed_shells = 0
    euler_total = 0
    genus_total = 0
    for group in shells:
        group_faces = set(group)
        group_edges = [key for key, uses in edges.items() if any(u.face in group_faces for u in uses)]
        group_vertices: set[int] = set()
        for face in group:
            group_vertices.update(faces[face])
        chi = len(group_vertices) - len(group_edges) + len(group_faces)
        euler_total += chi
        if all(len(edges[key]) == 2 for key in group_edges):
            closed_shells += 1
            genus = (2 - chi) / 2
            if genus >= 0 and abs(genus - round(genus)) < 1e-6:
                genus_total += int(round(genus))

    face_total = len(faces)
    quad_ratio = (sizes[4] / face_total) if face_total else 0.0
    area_stats = _stats(face_areas)

    return {
        "counts": {
            "vertices": len(verts),
            "vertices_referenced": len(referenced),
            "vertices_isolated": len(verts) - len(referenced),
            "faces": face_total,
            "quads": sizes[4],
            "triangles": sizes[3],
            "ngons": sum(count for size, count in sizes.items() if size > 4),
            "edges": len(edges),
            "boundary_edges": len(boundary_edges),
            "nonmanifold_edges": len(nonmanifold_edges),
            "shells": len(shells),
            "shells_closed": closed_shells,
            "quads_nonplanar": nonplanar,
        },
        "ratios": {
            "quad_ratio": quad_ratio,
            "triangle_ratio": (sizes[3] / face_total) if face_total else 0.0,
            "ngon_ratio": (sum(c for s, c in sizes.items() if s > 4) / face_total) if face_total else 0.0,
            "winding_consistency": winding_consistency,
            "degenerate_ratio": (len(degenerate) / face_total) if face_total else 0.0,
            "duplicate_ratio": (len(duplicate) / face_total) if face_total else 0.0,
            "nonplanar_quad_ratio": (nonplanar / quad_faces) if quad_faces else 0.0,
            "irregular_interior_ratio": (len(irregular_interior) / len(interior)) if interior else 0.0,
            "irregular_boundary_ratio": (len(irregular_boundary) / len(boundary_vertices)) if boundary_vertices else 0.0,
        },
        "geometry": {
            "surface_area": sum(face_areas),
            "face_area": area_stats,
            "euler_characteristic": euler_total,
            "genus_total": genus_total,
        },
        "vertices": {
            "interior": len(interior),
            "boundary": len(boundary_vertices),
            "valence_histogram": {str(k): v for k, v in sorted(valence.items())},
        },
        "notes": {
            "planarity_tolerance": PLANARITY_TOLERANCE,
            "boundary_edge_loops": len(boundary_edges),
        },
    }


def edge_loops(edges: dict[tuple[int, int], list[EdgeUse]]) -> list[list[tuple[int, int]]]:
    """Group boundary edges into connected chains (one entry per open border)."""
    boundary = [key for key, uses in edges.items() if len(uses) == 1]
    adjacency: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for key in boundary:
        a, b = key
        adjacency[a].append(key)
        adjacency[b].append(key)
    seen: set[tuple[int, int]] = set()
    chains: list[list[tuple[int, int]]] = []
    for key in boundary:
        if key in seen:
            continue
        chain = [key]
        seen.add(key)
        cursor = key[1]
        while True:
            nxt = next((e for e in adjacency[cursor] if e not in seen), None)
            if nxt is None:
                break
            seen.add(nxt)
            chain.append(nxt)
            cursor = nxt[1] if nxt[0] == cursor else nxt[0]
        chains.append(chain)
    return chains


def iter_faces(mesh: Mesh) -> Iterable[tuple[int, tuple[int, ...]]]:
    return enumerate(mesh.faces)
