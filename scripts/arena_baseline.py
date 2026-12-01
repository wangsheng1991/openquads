#!/usr/bin/env python
"""Measure what the 3D Arena corpus actually ships, per model.

    python scripts/arena_baseline.py --models Meshy-7,TRELLIS.2-4B --out /tmp/arena.md

The arena (https://huggingface.co/spaces/3d-arena/3d-arena, dataset `3d-arena/3d-arena`,
MIT) holds one rendered answer per prompt per model. It is the only public corpus of
current image-to-3D output we can point at without generating anything ourselves, so it
answers a question this repository has so far only asserted: what does a download
contain?

The meshes are never kept. They are written to a temporary directory, measured, and
deleted — docs/COMPLIANCE.md §4, and the numbers here are the deliverable.

Two costs are separated on purpose:

    triangles   read from the glTF accessors, no geometry loaded — cheap, always reported
    topology    needs welding and an edge map, so it runs only under --max-triangles

Anything above the cap is reported as unmeasured rather than approximated: a metric
that quietly changes definition at size is worse than a gap.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openquads.gltf import count_triangles, read_glb  # noqa: E402
from openquads.metrics import measure  # noqa: E402

DATASET = "https://huggingface.co/datasets/3d-arena/3d-arena/resolve/main"
DEFAULT_MODELS = [
    "Meshy-5",
    "Meshy-6",
    "Meshy-7",
    "Hunyuan3D-2",
    "Hunyuan3D-2.1",
    "TRELLIS",
    "TRELLIS.2-4B",
    "TripoSG",
    "InstantMesh",
    "Hi3DGen",
]


def fetch(url: str, destination: Path | None = None, timeout: int = 300) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "openquads-arena-probe"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    if destination is not None:
        destination.write_bytes(data)
    return data


def metadata(cache: Path) -> list[dict]:
    if not cache.exists():
        print("metadata: downloading outputs/metadata.jsonl", flush=True)
        cache.write_bytes(fetch(f"{DATASET}/outputs/metadata.jsonl"))
    return [json.loads(line) for line in cache.read_text().splitlines() if line.strip()]


def rows_for(model: str, entries: list[dict], prompts: int, cap: int, workdir: Path) -> list[dict]:
    files = sorted(entries, key=lambda entry: entry["input"])
    if not files:
        return []
    step = max(1, len(files) // prompts)
    chosen = [files[i] for i in range(0, len(files), step)][:prompts]
    out = []
    for entry in chosen:
        name = entry["file_name"]
        local = workdir / Path(name).name
        url = f"{DATASET}/outputs/{urllib.parse.quote(name)}"
        try:
            fetch(url, local)
        except Exception as error:  # noqa: BLE001 - a corpus probe reports and moves on
            print(f"  {model}: {name} download failed: {error}", flush=True)
            continue
        row = {"model": model, "input": entry["input"], "bytes": local.stat().st_size}
        try:
            row["triangles"] = count_triangles(local)
            if row["triangles"] <= cap:
                counts = measure(read_glb(local))["counts"]
                row["boundary_edges"] = counts["boundary_edges"]
                row["nonmanifold_edges"] = counts["nonmanifold_edges"]
                row["shells"] = counts["shells"]
                row["shells_closed"] = counts["shells_closed"]
        except Exception as error:  # noqa: BLE001
            print(f"  {model}: {name} measurement failed: {error}", flush=True)
        finally:
            local.unlink(missing_ok=True)
        print(f"  {model:<16} {entry['input'][:44]:<46} {row.get('triangles', '?'):>9} tris", flush=True)
        out.append(row)
    return out


def to_markdown(rows: list[dict], models: list[str], prompts: int, cap: int) -> str:
    measured = [row for row in rows if "boundary_edges" in row]
    lines = [
        "# What an arena download is",
        "",
        f"{len(rows)} files: {prompts} prompts per model across {len(models)} models, taken by",
        "position in the prompt list rather than by looking at the output. Meshes are",
        "downloaded, measured and deleted; none is kept or committed.",
        "",
        "| model | files | triangles, median (min–max) | boundary edges | non-manifold | shells |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for model in models:
        group = [row for row in rows if row["model"] == model]
        if not group:
            continue
        tris = sorted(row["triangles"] for row in group if "triangles" in row)
        topo = [row for row in group if "boundary_edges" in row]
        span = f"{tris[len(tris) // 2]:,} ({min(tris):,}–{max(tris):,})" if tris else "—"
        if topo:
            boundary = sum(row["boundary_edges"] for row in topo)
            nonmanifold = sum(row["nonmanifold_edges"] for row in topo)
            shells = sum(row["shells"] for row in topo)
            note = "" if len(topo) == len(group) else f" ({len(topo)}/{len(group)})"
            cells = f"{boundary:,}{note} | {nonmanifold:,}{note} | {shells:,}{note}"
        else:
            cells = "— | — | —"
        lines.append(f"| {model} | {len(group)} | {span} | {cells} |")
    if measured:
        total_tris = sum(row["triangles"] for row in measured)
        lines += [
            "",
            f"Topology measured on {len(measured)} "
            f"{'file' if len(measured) == 1 else 'files'} under {cap:,} triangles: "
            f"{sum(row['boundary_edges'] for row in measured):,} boundary edges, "
            f"{sum(row['nonmanifold_edges'] for row in measured):,} non-manifold edges, "
            f"{total_tris:,} triangles in total.",
        ]
    lines += [
        "",
        "Welded at 1e-6 in the file's own units before edges are counted; a coarser weld",
        "merges shells that only touch, and the shell count moves with it.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--prompts", type=int, default=3, help="files per model")
    parser.add_argument("--max-triangles", type=int, default=400_000, help="topology runs only below this")
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "arena-metadata.jsonl")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    models = [model.strip() for model in args.models.split(",") if model.strip()]
    entries = metadata(args.cache)
    by_model: dict[str, list[dict]] = {}
    for entry in entries:
        by_model.setdefault(entry["model"], []).append(entry)

    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for model in models:
            if model not in by_model:
                print(f"{model}: not in the arena metadata", flush=True)
                continue
            rows += rows_for(model, by_model[model], args.prompts, args.max_triangles, workdir)

    markdown = to_markdown(rows, models, args.prompts, args.max_triangles)
    if args.out:
        args.out.write_text(markdown)
    print(markdown)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
