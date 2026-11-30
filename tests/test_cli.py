from __future__ import annotations

import json

from openquads.cli import main


def test_samples_then_score(tmp_path, capsys):
    outdir = tmp_path / "samples"
    assert main(["samples", str(outdir)]) == 0
    assert (outdir / "quad-grid.obj").exists()

    record = tmp_path / "score.json"
    assert main(["score", str(outdir / "quad-cube.obj"), "--json", str(record)]) == 0
    printed = capsys.readouterr().out
    assert "composite" in printed
    data = json.loads(record.read_text(encoding="utf-8"))
    assert data["score"]["topology"] == 100.0


def test_compare_cli_writes_markdown(tmp_path, capsys):
    samples = tmp_path / "samples"
    main(["samples", str(samples)])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "corpus": "cli",
                "items": [
                    {
                        "id": "grid",
                        "ours": "samples/quad-grid.obj",
                        "baseline": "samples/tri-cube.obj",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    md = tmp_path / "report.md"
    assert main(["compare", str(manifest), "--md", str(md)]) == 0
    text = md.read_text(encoding="utf-8")
    assert "# Scorecard — cli" in text
    capsys.readouterr()
