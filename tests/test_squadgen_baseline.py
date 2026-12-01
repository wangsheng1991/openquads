from __future__ import annotations

import json
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import squadgen_baseline  # noqa: E402


ASCII_QUAD_GRID = """ply
format ascii 1.0
element vertex 9
property float x
property float y
property float z
element face 4
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
2 0 0
0 1 0
1 1 0
2 1 0
0 2 0
1 2 0
2 2 0
4 0 1 4 3
4 1 2 5 4
4 3 4 7 6
4 4 5 8 7
"""


def _plant(tmp_path: Path, asset: str = "nut", gen: str = "gen_000", quality: dict | None = None) -> Path:
    gen_dir = tmp_path / asset / gen
    gen_dir.mkdir(parents=True)
    (gen_dir / "extracted_quad.ply").write_text(ASCII_QUAD_GRID, encoding="utf-8")
    if quality is not None:
        (gen_dir / "extracted_quad_quadquality.json").write_text(json.dumps([quality]), encoding="utf-8")
    (gen_dir / "timing.json").write_text(json.dumps({"sample_time": 12.5, "total_time": 20.0}), encoding="utf-8")
    return gen_dir


def test_measure_merges_our_card_with_quadtools_numbers(tmp_path):
    _plant(
        tmp_path,
        quality={"FratioN": 0.25, "EratioN": 1.0, "SJ": 0.5, "Genus": 0, "NumOfComplex": 0},
    )
    samples = squadgen_baseline.discover(tmp_path)
    assert len(samples) == 1
    assert samples[0].asset == "nut"
    assert samples[0].gen == "gen_000"

    row = squadgen_baseline.measure(samples[0])
    assert row["faces"] == 4
    assert row["quads"] == 4
    assert row["quad_purity"] == 1.0
    assert row["fratio_n"] == 0.25
    assert row["eratio_n"] == 1.0
    assert row["sample_time"] == 12.5
    assert 0.0 <= row["composite"] <= 100.0


def test_missing_quadtools_report_leaves_the_number_missing(tmp_path):
    _plant(tmp_path)
    samples = squadgen_baseline.discover(tmp_path)
    row = squadgen_baseline.measure(samples[0])
    assert row["fratio_n"] is None

    summary = squadgen_baseline.aggregate([row])
    assert summary["samples"] == 1
    assert summary["fratio_n"] is None
    assert summary["quad_purity"] == 1.0


def test_markdown_lists_every_sample_and_the_disclaimer(tmp_path):
    _plant(tmp_path, asset="nut", gen="gen_000", quality={"FratioN": 0.25, "EratioN": 1.0})
    _plant(tmp_path, asset="nut", gen="gen_001")
    rows = [squadgen_baseline.measure(sample) for sample in squadgen_baseline.discover(tmp_path)]
    summary = squadgen_baseline.aggregate(rows)
    markdown = squadgen_baseline.to_markdown(rows, summary)

    assert "| asset |" in markdown
    assert "| nut/gen_000 |" in markdown
    assert "| nut/gen_001 |" in markdown
    assert "QuadTools' own" in markdown
    assert summary["assets"] == 1
    assert summary["samples"] == 2


def test_discover_ignores_a_tree_without_generated_samples(tmp_path):
    (tmp_path / "nut" / "gen_000").mkdir(parents=True)
    assert squadgen_baseline.discover(tmp_path) == []
