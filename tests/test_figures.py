from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import make_figures  # noqa: E402
from openquads.mesh import quad_cube, quad_grid  # noqa: E402


def test_boundary_edges_of_an_open_grid_and_a_closed_cube():
    # A 2x2 grid has 4 interior edges shared by two faces and 8 on the rim.
    assert len(make_figures._boundary_edges(quad_grid(rows=2, cols=2))) == 8
    assert make_figures._boundary_edges(quad_cube()) == []


def test_render_mesh_emits_one_polygon_per_face():
    mesh = quad_grid(rows=2, cols=2)
    svg, box = make_figures.render_mesh(mesh, x=0.0, y=0.0, size=200.0)
    assert svg.count("<polygon") == len(mesh.faces)
    assert box == (0.0, 0.0, 200.0, 200.0)


def test_boundary_highlight_only_draws_where_faces_are_missing():
    open_svg, _ = make_figures.render_mesh(
        quad_grid(rows=2, cols=2), x=0.0, y=0.0, size=200.0, show_boundary=True
    )
    closed_svg, _ = make_figures.render_mesh(
        quad_cube(), x=0.0, y=0.0, size=200.0, show_boundary=True
    )
    assert open_svg.count("<line") == 8
    assert closed_svg.count("<line") == 0


def test_pipeline_figure_is_written_with_the_claim_it_makes(tmp_path):
    make_figures.figure_pipeline(tmp_path / "pipeline.svg")
    text = (tmp_path / "pipeline.svg").read_text()
    assert text.startswith("<svg")
    assert "this project" in text
    assert "TRELLIS.2" in text


def test_every_figure_the_docs_reference_exists():
    missing = []
    for page in [(_ROOT / "README.md"), *sorted((_ROOT / "docs").glob("*.md"))]:
        for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", page.read_text()):
            if target.startswith("http"):
                continue
            if not (page.parent / target).exists():
                missing.append(f"{page.relative_to(_ROOT)} -> {target}")
    assert missing == []
