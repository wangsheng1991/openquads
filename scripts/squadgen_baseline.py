#!/usr/bin/env python
"""Score a SQuadGen run with our own card, so the baseline is measured the same way we are.

    python scripts/squadgen_baseline.py /path/to/results/infer_sqdiffuse/test_8192
    python scripts/squadgen_baseline.py /path/to/results --json base.json --md base.md

SQuadGen writes one folder per input asset holding ``gen_XXX/extracted_quad.ply``
plus QuadTools' per-sample quality report and a per-stage ``timing.json``. This
script walks that tree, scores every emitted quad layout with
``openquads.score``, and merges in the two numbers QuadTools measures itself --
``FratioN`` / ``EratioN`` -- so a reader can see our card and theirs side by side
without having to trust either one alone.

Nothing here talks to the network or to a GPU: it reads files a SQuadGen run
already left behind. Assets stay local -- see docs/COMPLIANCE.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openquads import score as scorecard  # noqa: E402
from openquads.mesh import read_mesh  # noqa: E402


@dataclass
class Sample:
    """One generated layout: which asset, which seed, and where its files are."""

    asset: str
    gen: str
    quad: Path
    quality: Path | None
    timing: Path | None


def discover(results_dir: Path) -> list[Sample]:
    """Find every ``gen_*/extracted_quad.ply`` under a results tree, sorted by name."""
    samples: list[Sample] = []
    for quad in sorted(results_dir.glob("*/gen_*/extracted_quad.ply")):
        gen_dir = quad.parent
        samples.append(
            Sample(
                asset=gen_dir.parent.name,
                gen=gen_dir.name,
                quad=quad,
                quality=_first_existing(
                    gen_dir / "extracted_quad_quadquality.json",
                    gen_dir / "extracted_quad.json",
                ),
                timing=gen_dir / "timing.json",
            )
        )
    return samples


def _first_existing(*paths: Path) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def read_quad_quality(path: Path | None) -> dict:
    """QuadTools' report is a list of sub-meshes; the first entry is the whole thing."""
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if isinstance(payload, list):
        return payload[0] if payload else {}
    return payload if isinstance(payload, dict) else {}


def read_timing(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def measure(sample: Sample) -> dict:
    """Score one layout and flatten it into a single row."""
    mesh = read_mesh(sample.quad)
    card = scorecard.assess(mesh)
    faces = card["faces"]
    quads = card["quads"]
    quality = read_quad_quality(sample.quality)
    timing = read_timing(sample.timing)
    return {
        "asset": sample.asset,
        "gen": sample.gen,
        "faces": faces,
        "quads": quads,
        "quad_purity": round(quads / faces, 3) if faces else 0.0,
        "composite": card["score"]["composite"],
        "topology": card["score"]["topology"],
        "geometry": card["score"]["geometry"],
        "editability": card["score"]["editability"],
        "texture": card["score"]["texture"],
        "fratio_n": quality.get("FratioN"),
        "eratio_n": quality.get("EratioN"),
        "strip_star": quality.get("SJ"),
        "genus": quality.get("Genus"),
        "complex_vertices": quality.get("NumOfComplex"),
        "irregular_vertices": quality.get("NumOfIrregularVertices"),
        "boundaries": quality.get("NumOfBoundaries"),
        "sample_time": timing.get("sample_time"),
        "total_time": timing.get("total_time"),
    }


def _mean(values: list[float]) -> float | None:
    clean = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.fmean(clean), 3) if clean else None


def aggregate(rows: list[dict]) -> dict:
    """Per-asset and overall summaries; missing QuadTools numbers stay missing."""
    per_asset: dict[str, dict] = {}
    for row in rows:
        per_asset.setdefault(row["asset"], {"samples": 0, "composite": [], "fratio_n": [], "quad_purity": []})
        bucket = per_asset[row["asset"]]
        bucket["samples"] += 1
        bucket["composite"].append(row["composite"])
        bucket["quad_purity"].append(row["quad_purity"])
        if row["fratio_n"] is not None:
            bucket["fratio_n"].append(row["fratio_n"])
    summary = {
        name: {
            "samples": bucket["samples"],
            "composite": _mean(bucket["composite"]),
            "quad_purity": _mean(bucket["quad_purity"]),
            "fratio_n": _mean(bucket["fratio_n"]),
        }
        for name, bucket in sorted(per_asset.items())
    }
    return {
        "samples": len(rows),
        "assets": len(per_asset),
        "composite": _mean([r["composite"] for r in rows]),
        "topology": _mean([r["topology"] for r in rows]),
        "geometry": _mean([r["geometry"] for r in rows]),
        "editability": _mean([r["editability"] for r in rows]),
        "texture": _mean([r["texture"] for r in rows]),
        "quad_purity": _mean([r["quad_purity"] for r in rows]),
        "fratio_n": _mean([r["fratio_n"] for r in rows if r["fratio_n"] is not None]),
        "eratio_n": _mean([r["eratio_n"] for r in rows if r["eratio_n"] is not None]),
        "sample_time": _mean([r["sample_time"] for r in rows if r["sample_time"] is not None]),
        "per_asset": summary,
    }


def to_markdown(rows: list[dict], summary: dict) -> str:
    lines = [
        "# SQuadGen baseline measured by the OpenQuads card",
        "",
        f"{summary['samples']} generated layouts from {summary['assets']} assets.",
        "",
        "| asset | faces | quads | purity | composite | topo | geom | edit | fratio_n | eratio_n | s |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        fratio_n = "-" if row["fratio_n"] is None else f"{row['fratio_n']:.3f}"
        eratio_n = "-" if row["eratio_n"] is None else f"{row['eratio_n']:.3f}"
        seconds = "-" if row["sample_time"] is None else f"{row['sample_time']:.0f}"
        lines.append(
            f"| {row['asset']}/{row['gen']} | {row['faces']} | {row['quads']} | {row['quad_purity']:.2f} "
            f"| {row['composite']:.1f} | {row['topology']:.1f} | {row['geometry']:.1f} "
            f"| {row['editability']:.1f} | {fratio_n} | {eratio_n} | {seconds} |"
        )
    lines += [
        "",
        "`purity` is quads / faces as we read the file; `fratio_n` and `eratio_n` are QuadTools' own",
        "loop-simplicity numbers for the same mesh. `s` is SQuadGen's sampling time, not the whole run.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a SQuadGen results tree with the OpenQuads card.")
    parser.add_argument("results", type=Path, help="directory holding <asset>/gen_*/extracted_quad.ply")
    parser.add_argument("--json", type=Path, default=None, help="write the full table here")
    parser.add_argument("--md", type=Path, default=None, help="write the markdown table here")
    parser.add_argument("--limit", type=int, default=0, help="stop after N samples (0 = all)")
    args = parser.parse_args(argv)

    samples = discover(args.results)
    if not samples:
        print(f"no extracted_quad.ply under {args.results}", file=sys.stderr)
        return 1
    if args.limit:
        samples = samples[: args.limit]

    rows = [measure(sample) for sample in samples]
    summary = aggregate(rows)
    markdown = to_markdown(rows, summary)

    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    if args.md:
        args.md.write_text(markdown)
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
