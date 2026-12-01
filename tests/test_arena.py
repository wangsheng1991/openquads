"""The arena probe's table builder — the only part of it a test can run offline."""

from __future__ import annotations

import sys
from pathlib import Path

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
