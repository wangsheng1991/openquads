"""Pairing: triangles into quads, on a mesh whose answer is known.

The duck is the only asset in the repository, and it is a quad mesh, so the test
can triangulate it, throw the diagonals in, and check what comes back — no
network, no vendor file, and the same numbers as docs/QUAD-LAYER.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from openquads.mesh import Mesh, read_mesh
from openquads.metrics import measure
from openquads.topology import pairing

_ROOT = Path(__file__).resolve().parents[1]
_DUCK = _ROOT / "assets" / "real" / "duck_quad.ply"


def square_triangles(tilt: float = 0.0):
    """Two triangles sharing the diagonal of a unit square, optionally folded."""
    vertices = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, tilt)]
    return Mesh(vertices=vertices, faces=[(0, 1, 2), (0, 2, 3)])


def test_two_triangles_of_a_square_become_one_quad():
    result = pairing.pair(square_triangles())
    assert result.quads == 1
    assert result.leftover == 0
    # the shared diagonal is 0–2, so the corners come back as 1, 0, 3, 2
    assert result.mesh.faces == [(1, 0, 3, 2)]
    assert result.face_share == 1.0


def test_a_fold_is_left_as_two_triangles():
    # past the angle limit the pair is a crease, not a face: at tilt 1.5 the two
    # normals are more than 60° apart and the quad is refused
    result = pairing.pair(square_triangles(tilt=1.5))
    assert result.quads == 0
    assert result.leftover == 2


def test_the_duck_survives_a_triangulation_round_trip():
    duck = read_mesh(_DUCK)
    triangles = [
        (face[0], face[i], face[i + 1]) for face in duck.faces for i in range(1, len(face) - 1)
    ]
    result = pairing.pair(Mesh(vertices=list(duck.vertices), faces=triangles))
    assert result.triangles_in == 4288
    # docs/QUAD-LAYER.md quotes 1,986 quads and 92.6%: the same run, not an estimate
    assert result.quads == 1986
    assert result.quad_share == pytest.approx(0.926, abs=0.002)
    counts = measure(result.mesh)["counts"]
    assert counts["shells"] == 1
    assert counts["boundary_edges"] == 0
    assert counts["nonmanifold_edges"] == 0
    # a quad replaces two triangles but keeps every vertex and the whole surface
    assert counts["vertices"] == len(duck.vertices)


def test_pairing_the_same_file_twice_gives_the_same_faces():
    first = pairing.pair(square_triangles(tilt=0.1)).mesh.faces
    second = pairing.pair(square_triangles(tilt=0.1)).mesh.faces
    assert first == second


def test_a_quad_mesh_has_nothing_to_pair():
    with pytest.raises(ValueError):
        pairing.pair(read_mesh(_DUCK))


def test_the_row_reports_before_and_after():
    sys.path.insert(0, str(_ROOT / "scripts"))
    import quad_layer

    row = {
        "model": "X",
        "before": {"faces": 40000, "shells": 15, "boundary_edges": 0, "nonmanifold_edges": 0},
        "after": {"faces": 22730, "shells": 15, "boundary_edges": 0, "nonmanifold_edges": 0},
        "quads": 17270,
        "leftover": 5460,
        "quad_share": 0.76,
        "area_lost": -0.0029,
    }
    text = quad_layer.to_markdown(row)
    assert "| `X` | 40,000 | 22,730 | 17,270 | 76.0% | -0.29% | 15 → 15 | 0 → 0 | 0 → 0 |" in text
