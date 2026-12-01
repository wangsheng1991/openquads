"""The arena probe's table builder — the only part of it a test can run offline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import arena_baseline  # noqa: E402


def test_one_row_per_model_and_unmeasured_files_stay_unmeasured():
    rows = [
        {"model": "A", "input": "p", "triangles": 100, "boundary_edges": 0, "nonmanifold_edges": 0, "shells": 1},
        {"model": "A", "input": "q", "triangles": 300, "boundary_edges": 4, "nonmanifold_edges": 2, "shells": 2},
        {"model": "B", "input": "p", "triangles": 10_000_000},
    ]
    text = arena_baseline.to_markdown(rows, ["A", "B"], 2, 400_000)
    # median of an even list is the upper one, stated rather than averaged
    assert "| A | 2 | 300 (100–300) | 4 | 2 | 3 |" in text
    # Above the cap the topology cells are a dash, never a guess.
    assert "| B | 1 | 10,000,000 (10,000,000–10,000,000) | — | — | — |" in text


def test_partially_measured_model_says_how_many_were_measured():
    rows = [
        {"model": "A", "input": "p", "triangles": 100, "boundary_edges": 1, "nonmanifold_edges": 0, "shells": 1},
        {"model": "A", "input": "q", "triangles": 9_000_000},
    ]
    text = arena_baseline.to_markdown(rows, ["A"], 2, 400_000)
    assert "(1/2)" in text


def test_flatness_table_counts_sheets_and_leaves_failures_out():
    import arena_flatness

    rows = [
        {"model": "A", "input": "solid", "triangles": 40_000, "thin": 0.47},
        {"model": "A", "input": "sheet", "triangles": 297_746, "thin": 0.002},
        {"model": "A", "input": "broken", "error": "HTTP 404"},
        {"model": "B", "input": "solid", "triangles": 12_664, "thin": 0.55},
    ]
    text = arena_flatness.to_markdown(rows, ["A", "B", "C"])
    # one of three measured files in A is a sheet; the failed file is not a zero
    assert "| A | 2 | 297,746 | **0.0020** | 0.470 | 1 |" in text
    assert "| B | 1 | 12,664 | **0.5500** | 0.550 | 0 |" in text
    # a model the census could not reach says so instead of vanishing
    assert "| C | 0 | — | — | — | — |" in text
    assert "`A` 0.0020 · 297,746 triangles · sheet" in text


def test_thinness_is_a_ratio_and_a_degenerate_box_is_absent():
    import arena_flatness

    assert arena_flatness.thinness(((-1.0, -1.0, 0.0), (1.0, 1.0, 0.002))) == pytest.approx(0.001)
    assert arena_flatness.thinness(None) is None
    assert arena_flatness.thinness(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))) is None
