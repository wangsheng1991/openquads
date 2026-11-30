from __future__ import annotations

import json

from quadsmith import compare
from quadsmith.mesh import quad_cube, quad_grid, tri_cube, write_mesh


def _manifest(tmp_path, items):
    data = {"corpus": "unit-test", "baseline_label": "baseline-api", "items": items}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_compare_scores_both_sides_and_aggregates(tmp_path):
    write_mesh(quad_grid(rows=4, cols=4), tmp_path / "ours.obj")
    write_mesh(tri_cube(), tmp_path / "base.obj")
    manifest = _manifest(tmp_path, [{"id": "a", "ours": "ours.obj", "baseline": "base.obj"}])

    result = compare.run(manifest)
    assert result["corpus"] == "unit-test"
    assert result["summary"]["items"] == 1
    assert result["summary"]["wins"] == 1
    assert result["items"][0]["delta"]["composite"] > 0


def test_markdown_contains_the_columns_a_reader_needs(tmp_path):
    write_mesh(quad_cube(), tmp_path / "ours.obj")
    write_mesh(quad_cube(), tmp_path / "base.obj")
    manifest = _manifest(tmp_path, [{"id": "cube", "ours": "ours.obj", "baseline": "base.obj"}])
    markdown = compare.to_markdown(compare.run(manifest))
    assert "| asset |" in markdown
    assert "baseline-api" in markdown
    assert "cube" in markdown
    # Identical meshes must land on a zero delta, not a rounding artefact.
    assert "+0.0" in markdown


def test_manifest_paths_resolve_next_to_the_manifest(tmp_path):
    sub = tmp_path / "nested"
    sub.mkdir()
    write_mesh(quad_cube(), tmp_path / "ours.obj")
    write_mesh(quad_cube(), tmp_path / "base.obj")
    manifest = sub / "manifest.json"
    manifest.write_text(
        json.dumps({"items": [{"id": "x", "ours": "../ours.obj", "baseline": "../base.obj"}]}),
        encoding="utf-8",
    )
    result = compare.run(manifest)
    assert result["summary"]["items"] == 1
