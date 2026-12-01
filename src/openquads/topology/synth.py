"""Procedural quad assets with known topology, one per failure mode.

The decoder experiment needs ground truth, and licensing a quad corpus is a
project of its own (see docs/COMPLIANCE.md). These generators are the cheap
floor: every asset is a quad mesh whose face list is known exactly, and the six
categories are chosen so that a linker fails for six different reasons.

They are not a benchmark of visual quality — they are a stress rig. Real data
arrives in G1/G3; the rig answers "does the representation survive thin shells,
close parts and anisotropy" before any of that matters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..mesh import Mesh, quad_cube


@dataclass(frozen=True)
class SyntheticAsset:
    name: str
    category: str
    mesh: Mesh


def grid_plane(rows: int = 3, cols: int = 3, size: float = 1.0) -> Mesh:
    """Open flat grid: the easy case, with a boundary."""
    vertices: list[tuple[float, float, float]] = []
    for r in range(rows + 1):
        for c in range(cols + 1):
            vertices.append((size * c / cols, size * r / rows, 0.0))
    stride = cols + 1
    faces: list[tuple[int, ...]] = []
    for r in range(rows):
        for c in range(cols):
            a = r * stride + c
            faces.append((a, a + 1, a + stride + 1, a + stride))
    return Mesh(vertices=vertices, faces=faces)


def box(size: float = 1.0) -> Mesh:
    """Closed cube: flat faces, eight valence-3 corners."""
    return quad_cube(size)


def tube(segments: int = 8, radius: float = 0.5, height: float = 1.0) -> Mesh:
    """Open cylinder of quads: curvature, and two boundary rings."""
    vertices: list[tuple[float, float, float]] = []
    for z in (-height / 2, height / 2):
        for i in range(segments):
            angle = 2 * math.pi * i / segments
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), z))
    faces: list[tuple[int, ...]] = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((i, j, j + segments, i + segments))
    return Mesh(vertices=vertices, faces=faces)


def thin_shell(
    size: float = 1.0, gap: float = 0.01, rows: int = 2, cols: int = 2, offset: float = 0.25
) -> Mesh:
    """Two parallel sheets `gap` apart, laterally offset, as separate shells.

    The offset is what a fold looks like and what breaks proximity: a corner of the
    upper sheet sits almost exactly where a lower-sheet centroid's own corners do.
    Without an offset the same-sheet points are always strictly nearer and the
    category would test nothing.
    """
    lower = grid_plane(rows, cols, size)
    offset_vertices = len(lower.vertices)
    shift = (size / cols) * offset
    vertices = list(lower.vertices) + [
        (x + shift, y + shift, z + gap) for x, y, z in lower.vertices
    ]
    faces = list(lower.faces) + [
        tuple(i + offset_vertices for i in face) for face in lower.faces
    ]
    return Mesh(vertices=vertices, faces=faces)


def rod(length: float = 4.0, width: float = 0.1) -> Mesh:
    """A long thin box: anisotropy, where uniform sampling loses the ends."""
    cube = quad_cube(width)
    vertices = [(x * (length / width), y, z) for x, y, z in cube.vertices]
    return Mesh(vertices=vertices, faces=list(cube.faces))


def close_parts(size: float = 1.0, gap: float = 0.02, small: float = 0.1) -> Mesh:
    """A big box with a small one bolted alongside it.

    Sizing is the point: a small part next to a big face puts four vertices closer
    to that face's centroid than the face's own corners are, which is the mechanical
    assembly failure — and the reason this is two shells, not one welded mesh.
    """
    main = quad_cube(size)
    offset = len(main.vertices)
    shift = size / 2 + gap + small / 2
    vertices = list(main.vertices) + [
        (x + shift, y, z) for x, y, z in quad_cube(small).vertices
    ]
    faces = list(main.faces) + [
        tuple(i + offset for i in face) for face in quad_cube(small).faces
    ]
    return Mesh(vertices=vertices, faces=faces)


# Every generator draws its parameters from the rng. That matters more than it
# looks: a fixed-parameter generator makes a "corpus" that is the same six meshes
# repeated, and a learned linker memorises the six instead of learning the task.
# A 192-asset corpus from fixed generators is 32 copies, six times over — it took
# a GPU run reaching a suspicious 1.000 to notice.
GENERATORS = {
    "flat": lambda rng: grid_plane(
        rows=rng.randint(2, 5), cols=rng.randint(2, 5), size=rng.uniform(0.6, 1.4)
    ),
    "closed-box": lambda rng: box(rng.uniform(0.6, 1.4)),
    "curved-tube": lambda rng: tube(
        segments=rng.randrange(8, 26, 2),
        radius=rng.uniform(0.25, 0.75),
        height=rng.uniform(0.5, 2.0),
    ),
    "thin-shell": lambda rng: thin_shell(
        size=rng.uniform(0.8, 1.2),
        gap=rng.uniform(0.005, 0.02),
        rows=rng.randint(2, 4),
        cols=rng.randint(2, 4),
        offset=rng.uniform(0.2, 0.35),
    ),
    "thin-rod": lambda rng: rod(length=rng.uniform(2.5, 6.0), width=rng.uniform(0.06, 0.15)),
    "close-parts": lambda rng: close_parts(
        size=rng.uniform(0.8, 1.2),
        gap=rng.uniform(0.01, 0.04),
        small=rng.uniform(0.06, 0.15),
    ),
}

CATEGORIES = tuple(GENERATORS)


def corpus(seed: int = 0, per_category: int = 2) -> list[SyntheticAsset]:
    """Deterministic corpus: `per_category` assets per failure mode."""
    import random

    rng = random.Random(seed)
    assets: list[SyntheticAsset] = []
    for category in CATEGORIES:
        for index in range(per_category):
            mesh = GENERATORS[category](rng)
            assets.append(
                SyntheticAsset(name=f"{category}-{index:02d}", category=category, mesh=mesh)
            )
    return assets
