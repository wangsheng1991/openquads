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
    for token in ("__DATA__", "__CASES__", "__TIE__", "__ZERO__", "__LOSE__"):
        assert token not in html, f"template placeholder {token} left unfilled"
    assert "://" not in html, "the page must not load anything from a network"
    assert len(html) < 3_000_000, "one page, not a bundle"
    for label in ["four nearest points", "centroid solver", "anchors (input)", "ground truth"]:
        assert label in html


def test_viewer_keeps_the_cases_proximity_wins(tmp_path):
    """The easy families stay in: a suite of only the failures is an advertisement."""
    cases = {case["label"]: case for case in make_viewer._payload()["cases"]}
    for label in ["flat 10×10", "closed box", "curved tube ×40", "thin rod 6:1"]:
        assert cases[label]["nearest"] == 1.0, label
        assert cases[label]["solved"] == 1.0, label


def test_viewer_shows_the_fold_at_two_densities():
    cases = {case["label"]: case for case in make_viewer._payload()["cases"]}
    small = cases["thin shell 10×10"]
    large = cases["two sheets 31×31 · 1,922 faces"]
    for case in (small, large):
        assert case["nearest"] == 0.0, case["label"]
        assert case["solved"] == 1.0, case["label"]
    assert large["faces"] > 1_500, "the scale case has to be at production density"


def test_viewer_publishes_the_noise_ladder_it_loses():
    cases = {case["label"]: case for case in make_viewer._payload()["cases"]}
    ladder = [cases[f"thin shell · noise {pct}% of a cell"]["solved"] for pct in (5, 10, 20)]
    assert ladder[0] > ladder[1] > ladder[2], f"the ladder must degrade: {ladder}"
    assert ladder[-1] < 0.25, f"the deep end must actually fail: {ladder[-1]}"
    # Every case carries both arms, and a solver that recovers everything adds no
    # boundary the ground truth does not already have.
    for case in cases.values():
        assert case["verdict"]
        assert [panel["label"] for panel in case["panels"]] == [
            "four nearest points",
            "centroid solver",
        ]
        if case["solved"] == 1.0:
            assert case["panels"][1]["openEdges"] == case["truthOpenEdges"], case["label"]


def test_viewer_carries_the_unselected_dozen():
    """The held-out group is the rebuttal to "you picked the cases"."""
    payload = make_viewer._payload()
    held = [case for case in payload["cases"] if case["group"] == "held"]
    assert payload["heldOut"]["count"] == len(held) == 12
    assert all("not chosen for this page" in case["note"] for case in held)
    assert payload["heldOut"]["solved"] == 1.0
    assert payload["heldOut"]["nearest"] < 0.8, payload["heldOut"]


def test_viewer_opens_with_a_real_asset():
    """The first thing on the page is one real, attributable artist mesh."""
    cases = make_viewer._payload()["cases"]
    duck = cases[0]
    assert duck["label"].startswith("duck")
    assert duck["faces"] == 2144
    assert 0.86 < duck["nearest"] < 0.88, duck["nearest"]
    assert duck["solved"] == 1.0
    assert "QuadTools4SquadGen" in duck["note"]


def test_flatness_census_figure_names_the_one_model_that_drives_it(tmp_path):
    make_figures.figure_arena_flatness(tmp_path / "flat.svg")
    text = (tmp_path / "flat.svg").read_text()
    assert "Not every download is an object" in text
    # the cluster, the count of sheets, and the depth that repeats
    assert "16 sheets, one model, one depth: 0.002" in text
    assert "2,296 of 2,313" in text
    assert "4,704,698" in text
    # every non-empty bin is drawn: 11 bars plus the page background, no zero bins
    assert text.count("<rect") == 13
