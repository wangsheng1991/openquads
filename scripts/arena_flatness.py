#!/usr/bin/env python
"""How flat is an arena download? A corpus-wide census from ranged reads.

    python scripts/arena_flatness.py --out /tmp/flat.json --md /tmp/flat.md

The arena corpus ships 2,313 GLBs and some of them are not objects. TRELLIS.2-4B's
answer to *a photograph of a portrait of a statue of a pharaoh wearing steampunk
glasses* arrives as **297,746 triangles inside 1.001 × 1.001 × 0.002** — a sheet,
one two-hundredth as thick as it is wide. Its declared accessor bounds say so, so
the finding does not depend on welding 300k triangles to believe it.

That one file is a sample of one. This is the census: every GLB in the corpus,
read through a ranged HTTP request for the first few kilobytes — the GLB JSON
chunk carries every POSITION accessor's declared ``min``/``max``, so a bounding
box costs ~32 KB instead of a 300 MB download. No mesh is built, nothing is
written to disk, nothing is kept (docs/COMPLIANCE.md §4).

The statistic is **thinness**: the smallest bounding-box extent over the largest.
A solid scanned or generated object in this corpus sits around 0.4–0.8; a sheet is
under 0.01. The threshold is stated here rather than tuned, and the raw ratios are
in the JSON so a reader can move it.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))
sys.path.insert(0, str(_HERE))

from arena_baseline import DATASET, metadata  # noqa: E402
from openquads.gltf import ShortRead, declared_bbox, read_header  # noqa: E402

SHEET = 0.01  # thinnest extent / largest: below this the file is a sheet, not a solid
FIRST_BYTES = 32 * 1024
MAX_PREFIX = 8 * 1024 * 1024


def ranged_fetch(url: str, length: int, timeout: int = 120) -> bytes:
    """The first `length` bytes of `url`.

    A server that ignores ``Range`` answers with the whole file; slicing keeps the
    caller's contract either way, and the caller only ever grows the prefix.
    """
    request = urllib.request.Request(
        url,
        headers={"Range": f"bytes=0-{length - 1}", "User-Agent": "openquads-flat-census"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(length)


def triangles_in(gltf: dict) -> int:
    """Triangle count straight from the accessor counts — no geometry, no indices."""
    total = 0
    for mesh in gltf.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            if primitive.get("mode", 4) != 4:
                continue
            key = primitive["indices"] if "indices" in primitive else primitive["attributes"]["POSITION"]
            total += gltf["accessors"][key]["count"] // 3
    return total


def thinness(box) -> float | None:
    """Smallest bbox extent over the largest. None when the box has no size at all."""
    if box is None:
        return None
    (low, high) = box
    extents = [high[axis] - low[axis] for axis in range(3)]
    largest = max(extents)
    if largest <= 0:
        return None
    return min(extents) / largest


def probe(name: str, first: int = FIRST_BYTES) -> dict:
    """One file: fetch a prefix, grow it until the JSON chunk is whole, report the ratio."""
    url = f"{DATASET}/outputs/{urllib.parse.quote(name)}"
    row = {"model": name.split("/")[0], "input": Path(name).stem}
    length = first
    while True:
        data = ranged_fetch(url, length)
        try:
            gltf, total = read_header(data)
        except ShortRead:
            if length >= MAX_PREFIX:
                raise
            length *= 4
            continue
        break
    row["bytes"] = total
    row["triangles"] = triangles_in(gltf)
    box = declared_bbox(gltf)
    row["thin"] = thinness(box)
    row["prefix"] = len(data)
    return row


def to_markdown(rows: list[dict], models: list[str], sheet: float = SHEET) -> str:
    measured = [row for row in rows if row.get("thin") is not None]
    sheets = [row for row in measured if row["thin"] < sheet]
    lines = [
        "# How flat is an arena download",
        "",
        f"{len(rows)} files, read from their JSON headers alone: "
        f"{len(measured)} carry a bounding box, {len(sheets)} of those are under "
        f"{sheet:.0%} thickness.",
        "",
        "| model | files | triangles, median | thinnest | median thinness | sheets |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for model in models:
        group = [row for row in measured if row["model"] == model]
        if not group:
            lines.append(f"| {model} | 0 | — | — | — | — |")
            continue
        tris = sorted(row["triangles"] for row in group)
        thins = sorted(row["thin"] for row in group)
        count = sum(1 for row in group if row["thin"] < sheet)
        lines.append(
            f"| {model} | {len(group)} | {tris[len(tris) // 2]:,} | "
            f"**{thins[0]:.4f}** | {thins[len(thins) // 2]:.3f} | {count} |"
        )
    if sheets:
        lines += ["", "Thinnest files:", ""]
        for row in sorted(sheets, key=lambda item: item["thin"])[:10]:
            lines.append(
                f"- `{row['model']}` {row['thin']:.4f} · {row['triangles']:,} triangles · {row['input']}"
            )
    lines += [
        "",
        "Thinness is the smallest bounding-box extent over the largest, taken from the",
        "declared POSITION accessor bounds; a file without a declared box is left out",
        "rather than estimated. Nothing is downloaded whole, built or kept.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="", help="comma separated; default is every model")
    parser.add_argument("--limit", type=int, default=0, help="files per model, 0 is all of them")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--first-bytes", type=int, default=FIRST_BYTES)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/arena-metadata.jsonl"))
    parser.add_argument("--out", type=Path, default=None, help="write the raw rows here")
    parser.add_argument("--jsonl", type=Path, default=None, help="append each row here as it lands, and skip what is already in it")
    parser.add_argument("--md", type=Path, default=None, help="write the markdown table here")
    args = parser.parse_args(argv)

    entries = [entry for entry in metadata(args.cache) if entry["file_name"].lower().endswith(".glb")]
    if args.models:
        wanted = {model.strip() for model in args.models.split(",") if model.strip()}
        entries = [entry for entry in entries if entry["model"] in wanted]
    by_model: dict[str, list[dict]] = {}
    for entry in entries:
        by_model.setdefault(entry["model"], []).append(entry)

    models = args.models.split(",") if args.models else sorted(by_model)
    names: list[str] = []
    for model in models:
        group = sorted(by_model.get(model, []), key=lambda entry: entry["file_name"])
        if args.limit:
            group = group[: args.limit]
        names += [entry["file_name"] for entry in group]

    def key(name: str) -> str:
        """A file's identity for the resume log: its path inside the corpus, no suffix."""
        return name[: -len(".glb")] if name.lower().endswith(".glb") else name

    # A corpus census over the public internet gets interrupted. Every row is
    # written as it lands, and a rerun skips what is already there — which is also
    # what lets a long run be stopped and resumed without re-downloading anything.
    known: dict[str, dict] = {}
    if args.jsonl and args.jsonl.exists():
        for line in args.jsonl.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                known[row["name"]] = row
        print(f"resuming: {len(known)} rows already on disk", flush=True)

    pending = [name for name in names if key(name) not in known]
    print(f"{len(names)} GLB files across {len(models)} models, {len(pending)} to probe", flush=True)
    rows: list[dict] = [known[key(name)] for name in names if key(name) in known]
    lock = threading.Lock()
    sink = args.jsonl.open("a") if args.jsonl else None
    done = 0

    def run(name: str) -> dict:
        nonlocal done
        try:
            row = probe(name, args.first_bytes)
        except Exception as error:  # noqa: BLE001 - a census reports and moves on
            row = {"model": name.split("/")[0], "input": Path(name).stem, "error": str(error)}
        row["name"] = key(name)
        with lock:
            nonlocal done
            done += 1
            if sink is not None:
                sink.write(json.dumps(row) + "\n")
                sink.flush()
            if done % 200 == 0:
                print(f"  {done}/{len(pending)}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        rows += list(pool.map(run, pending))
    if sink is not None:
        sink.close()

    markdown = to_markdown(rows, models)
    if args.md:
        args.md.write_text(markdown)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))
    print(markdown)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
