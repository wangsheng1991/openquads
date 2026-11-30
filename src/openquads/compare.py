"""Side-by-side comparison against a commercial baseline.

The harness never calls a vendor API itself. You generate the baseline once, by
whatever means your licence allows, drop the exported meshes next to ours, and
list them in a manifest. That separation is deliberate:

* the comparison is reproducible from files, so a reader can re-run it;
* it keeps the project clear of any vendor's acceptable-use terms, several of
  which forbid using their outputs to train a competing model (docs/COMPLIANCE.md).

Manifest format (paths resolve relative to the manifest file)::

    {
      "corpus": "stone-30",
      "baseline_label": "Tripo P2.0 (API, 2026-11-28)",
      "items": [
        {"id": "camera-01", "ours": "../out/camera-01.obj", "baseline": "../base/camera-01.obj"}
      ]
    }
"""

from __future__ import annotations

import json
from pathlib import Path

from .mesh import read_mesh
from .score import assess, delta


def load_manifest(path: str | Path) -> dict:
    manifest_path = Path(path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "items" not in data or not isinstance(data["items"], list):
        raise ValueError(f"{path}: manifest needs an 'items' list")
    base = manifest_path.parent
    for item in data["items"]:
        if "id" not in item:
            raise ValueError(f"{path}: every item needs an 'id'")
        for key in ("ours", "baseline"):
            if key not in item:
                raise ValueError(f"{path}: item {item['id']!r} needs {key!r}")
            item[key] = str((base / item[key]).resolve())
    return data


def run(path: str | Path) -> dict:
    """Score every item on both sides and aggregate."""
    manifest = load_manifest(path)
    rows = []
    for item in manifest["items"]:
        ours = assess(read_mesh(item["ours"]))
        baseline = assess(read_mesh(item["baseline"]))
        rows.append(
            {
                "id": item["id"],
                "ours": ours,
                "baseline": baseline,
                "delta": delta(ours, baseline),
            }
        )
    return {
        "corpus": manifest.get("corpus", ""),
        "baseline_label": manifest.get("baseline_label", "baseline"),
        "items": rows,
        "summary": summarise(rows),
    }


def summarise(rows: list[dict]) -> dict:
    if not rows:
        return {"items": 0}
    keys = ["composite", "topology", "geometry", "editability", "texture"]
    means = {
        key: round(sum(row["ours"]["score"][key] for row in rows) / len(rows), 1)
        for key in keys
    }
    base_means = {
        key: round(sum(row["baseline"]["score"][key] for row in rows) / len(rows), 1)
        for key in keys
    }
    wins = sum(1 for row in rows if row["delta"]["composite"] > 0)
    ties = sum(1 for row in rows if row["delta"]["composite"] == 0)
    return {
        "items": len(rows),
        "ours_mean": means,
        "baseline_mean": base_means,
        "delta_mean": {key: round(means[key] - base_means[key], 1) for key in keys},
        "wins": wins,
        "ties": ties,
        "losses": len(rows) - wins - ties,
    }


def to_markdown(result: dict) -> str:
    label = result["baseline_label"]
    lines = [
        f"# Scorecard — {result['corpus'] or 'unnamed corpus'}",
        "",
        f"Baseline: **{label}**. Ours: this repository. Delta = ours − baseline, in points.",
        "",
        "| asset | faces | quads | topology | geometry | editability | texture | composite | Δ composite |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in result["items"]:
        ours, base = row["ours"], row["baseline"]
        lines.append(
            "| {id} | {faces} | {quads} | {t} | {g} | {e} | {x} | {c} | {d:+.1f} |".format(
                id=row["id"],
                faces=ours["faces"],
                quads=ours["quads"],
                t=f"{ours['score']['topology']:.1f} / {base['score']['topology']:.1f}",
                g=f"{ours['score']['geometry']:.1f} / {base['score']['geometry']:.1f}",
                e=f"{ours['score']['editability']:.1f} / {base['score']['editability']:.1f}",
                x=f"{ours['score']['texture']:.1f} / {base['score']['texture']:.1f}",
                c=f"{ours['score']['composite']:.1f} / {base['score']['composite']:.1f}",
                d=row["delta"]["composite"],
            )
        )
    summary = result["summary"]
    if summary.get("items"):
        lines += [
            "",
            f"**Mean composite:** ours {summary['ours_mean']['composite']:.1f} vs {label} "
            f"{summary['baseline_mean']['composite']:.1f} "
            f"({summary['delta_mean']['composite']:+.1f}). "
            f"Wins {summary['wins']} / ties {summary['ties']} / losses {summary['losses']} "
            f"of {summary['items']}.",
            "",
            "| pillar | ours | baseline | delta |",
            "| --- | --- | --- | --- |",
        ]
        for key in ("topology", "geometry", "editability", "texture"):
            lines.append(
                f"| {key} | {summary['ours_mean'][key]:.1f} | "
                f"{summary['baseline_mean'][key]:.1f} | {summary['delta_mean'][key]:+.1f} |"
            )
        lines += [
            "",
            "_The composite is a benchmark convention, not a physical measurement. "
            "Report the pillars with it, and run the human edit probe in "
            "docs/BENCHMARK.md before publishing a claim._",
        ]
    return "\n".join(lines) + "\n"
