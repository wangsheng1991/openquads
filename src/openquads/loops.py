"""Quad strip (edge-loop) extraction.

Artists judge a quad layout by whether the rings can be selected as one continuous
band: it is how a hole gets moved, a limb gets length, or a chamfer gets run. That
property has a precise graph definition, so it can be measured instead of
described:

* a quad has two *axes* — the pair of opposite edges (0, 2) and the pair (1, 3);
* crossing one edge of an axis enters the neighbour and continues on whichever
  axis in that neighbour contains the shared edge;
* a *strip* is one connected orbit of (face, axis) states.

A strip that never terminates on a boundary is *closed*, which is what makes a
ring selectable in one action. A layout can be 100% quads and still have almost no
closed strips — that is the gap this metric exists to expose.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .mesh import Mesh
from .metrics import EdgeUse, build_edge_map

AXIS_EDGES = {0: (0, 2), 1: (1, 3)}


@dataclass(frozen=True)
class Strip:
    faces: tuple[int, ...]
    axis: int
    closed: bool


def _quad_edges(face: tuple[int, ...]) -> list[tuple[int, int]]:
    return [(face[i], face[(i + 1) % 4]) for i in range(4)]


def _edge_index(vertices: tuple[int, int]) -> tuple[int, int]:
    a, b = vertices
    return (a, b) if a < b else (b, a)


def strips(mesh: Mesh) -> list[Strip]:
    """Return every quad strip as an orbit of (face, axis) states."""
    edge_map = build_edge_map(mesh)
    quad_edges: dict[int, list[tuple[int, int]]] = {}
    for index, face in enumerate(mesh.faces):
        if len(face) == 4:
            quad_edges[index] = [_edge_index(e) for e in _quad_edges(face)]

    def neighbour(face: int, edge_index: int) -> tuple[int, int] | None:
        """Neighbour across edge `edge_index` of `face`, with its own edge index."""
        key = quad_edges[face][edge_index]
        uses: list[EdgeUse] = edge_map[key]
        if len(uses) != 2:
            return None  # boundary, or a non-manifold fan: the strip stops here
        other = uses[0].face if uses[1].face == face else uses[1].face
        if other not in quad_edges:
            return None  # continuing into a triangle or n-gon is not a quad strip
        candidate = quad_edges[other]
        return (other, candidate.index(key))

    def step(state: tuple[int, int], edge_index: int) -> tuple[int, int] | None:
        face, _axis = state
        hit = neighbour(face, edge_index)
        if hit is None:
            return None
        other, their_edge = hit
        axis = 0 if their_edge in AXIS_EDGES[0] else 1
        return (other, axis)

    visited: set[tuple[int, int]] = set()
    out: list[Strip] = []
    for face in quad_edges:
        for axis in (0, 1):
            start = (face, axis)
            if start in visited:
                continue
            # Flood the orbit; `open_end` records a termination on either side.
            orbit = {start}
            frontier = [start]
            open_end = False
            while frontier:
                state = frontier.pop()
                for edge_index in AXIS_EDGES[state[1]]:
                    nxt = step(state, edge_index)
                    if nxt is None:
                        open_end = True
                        continue
                    if nxt not in orbit:
                        orbit.add(nxt)
                        frontier.append(nxt)
            visited |= orbit
            out.append(
                Strip(
                    faces=tuple(sorted({s[0] for s in orbit})),
                    axis=axis,
                    closed=not open_end,
                )
            )
    return out


def summarise(mesh: Mesh) -> dict:
    """Strip statistics used by the editability pillar."""
    found = strips(mesh)
    quad_face_count = sum(1 for face in mesh.faces if len(face) == 4)
    lengths = [len(s.faces) for s in found]
    closed = [s for s in found if s.closed]
    covered: set[int] = set()
    for strip in found:
        covered.update(strip.faces)
    return {
        "strips": len(found),
        "strips_closed": len(closed),
        "strip_closed_ratio": (len(closed) / len(found)) if found else 0.0,
        "strip_length_mean": (sum(lengths) / len(lengths)) if lengths else 0.0,
        "strip_length_max": max(lengths) if lengths else 0,
        "strip_face_coverage": (len(covered) / quad_face_count) if quad_face_count else 0.0,
    }


def iter_strip_faces(strip: Strip) -> Iterable[int]:
    return strip.faces
