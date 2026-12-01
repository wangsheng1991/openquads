from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import make_figures  # noqa: E402
import make_viewer  # noqa: E402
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
        text = page.read_text()
        targets = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
        targets += re.findall(r'<img[^>]+src="([^"]+)"', text)
        for target in targets:
            if target.startswith("http"):
                continue
            if not (page.parent / target).exists():
                missing.append(f"{page.relative_to(_ROOT)} -> {target}")
    assert missing == []


def test_results_grid_shows_both_outcomes(tmp_path):
    make_figures.figure_results_grid(tmp_path / "grid.svg")
    text = (tmp_path / "grid.svg").read_text()
    assert "recall 0.000" in text
    assert "recall 1.000" in text
    assert text.count("<polygon") > 20


def test_baseline_scatter_carries_the_two_verdicts(tmp_path):
    make_figures.figure_baseline_scatter(tmp_path / "base.svg")
    text = (tmp_path / "base.svg").read_text()
    assert "Two cards, two verdicts" in text
    assert text.count("<circle") >= 10


def test_viewer_bakes_one_self_contained_page(tmp_path):
    out = tmp_path / "viewer.html"
    assert make_viewer.main(["--out", str(out)]) == 0
    html = out.read_text()
    assert html.startswith("<!doctype html>")
    assert "__DATA__" not in html and "__ANCHORS__" not in html, "template placeholders left unfilled"
    assert "://" not in html, "the page must not load anything from a network"
    for label in ["four nearest points", "centroid solver", "anchors (input)", "ground truth"]:
        assert label in html


def test_viewer_panels_reproduce_the_decoder_gap():
    payload = make_viewer._payload()
    assert [p["label"] for p in payload["panels"]] == ["four nearest points", "centroid solver"]
    near, solved = payload["panels"]
    # Proximity fails on the fold and leaves far more open edges than the truth owns.
    assert near["recall"] == 0.0
    assert near["openEdges"] > payload["stats"]["truthOpenEdges"]
    # The centroid solver recovers every face and adds no boundary the truth lacks.
    assert solved["recall"] == 1.0
    assert solved["openEdges"] == payload["stats"]["truthOpenEdges"]
    assert near["faceCount"] == solved["faceCount"] == payload["stats"]["faces"]
    assert payload["stats"]["anchors"] > 0
    # Recall is the claim and it must not drift; the open-edge count of a mesh that
    # matched no face is derived from arbitrary tie-breaks, so it is not quoted.
    readme = (_ROOT / "README.md").read_text()
    assert "recovers **no face at all**" in readme
