#!/usr/bin/env python
"""G2 on real assets: strip a real quad layout's connectivity and try to rebuild it.

    python scripts/g2_real.py ~/assets/duck_quad.ply
    python scripts/g2_real.py ~/assets/*.ply --out real.md

The synthetic rig answers "does the representation work on shapes we invented".
This answers the question that matters for a public claim: on a quad layout a
human actually made, how much of it comes back from anchors alone, and where does
it break. Assets stay local — see docs/COMPLIANCE.md.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openquads.mesh import Mesh, read_mesh  # noqa: E402
from openquads.topology import harness  # noqa: E402


@dataclass
class Asset:
    name: str
    category: str
    mesh: Mesh


def quad_only(mesh: Mesh) -> Mesh:
    faces = [face for face in mesh.faces if len(face) == 4]
    return Mesh(vertices=list(mesh.vertices), faces=faces, source=mesh.source)


def report(path: Path, *, limit: int | None, quads_only: bool, width: int = 12) -> dict:
    mesh = read_mesh(path)
    total_faces = len(mesh.faces)
    quads = sum(1 for face in mesh.faces if len(face) == 4)
    if quads_only:
        mesh = quad_only(mesh)
    if limit and len(mesh.faces) > limit:
        mesh = quad_only(mesh) if quads_only else mesh
        keep = list(range(limit))
        used = sorted({corner for index in keep for corner in mesh.faces[index]})
        remap = {old: new for new, old in enumerate(used)}
        mesh = Mesh(
            vertices=[mesh.vertices[i] for i in used],
            faces=[tuple(remap[c] for c in mesh.faces[i]) for i in keep],
        )
    asset = Asset(name=path.stem, category="real", mesh=mesh)
    rows = {}
    def solver_linker(anchors):
        from openquads.topology import linkers

        return linkers.solver(anchors, k=4, width=width)

    for label, linker in (("nearest", harness.nearest_linker), ("solver", solver_linker)):
        start = time.time()
        result = harness.evaluate_asset(asset, linker, with_score=False)
        rows[label] = {
            "recall": round(result.matched / result.truth_faces, 4) if result.truth_faces else 0.0,
            "matched": result.matched,
            "truth": result.truth_faces,
            "built": result.built_faces,
            "exact": result.exact,
            "seconds": round(time.time() - start, 1),
        }
    return {
        "asset": path.name,
        "faces": total_faces,
        "quads": quads,
        "quad_ratio": round(quads / total_faces, 4) if total_faces else 0.0,
        "scored_faces": len(asset.mesh.faces),
        "arms": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=None, help="score the first N faces only")
    parser.add_argument("--quads-only", action="store_true", help="score only the quad faces")
    parser.add_argument("--width", type=int, default=12, help="shortlist width for the subset search")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    lines = [
        "# G2 on real assets",
        "",
        "Connectivity stripped, anchors kept, faces rebuilt. `recall` counts exact",
        "face-set matches against the original layout.",
        "",
        "| asset | faces | quad ratio | scored | nearest | solver | solver s |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for path in args.assets:
        info = report(path, limit=args.limit, quads_only=args.quads_only, width=args.width)
        near = info["arms"]["nearest"]
        solved = info["arms"]["solver"]
        lines.append(
            f"| {info['asset']} | {info['faces']} | {info['quad_ratio']:.2f} | {info['scored_faces']} | "
            f"{near['recall']:.3f} ({near['matched']}/{near['truth']}) | "
            f"{solved['recall']:.3f} ({solved['matched']}/{solved['truth']}) | {solved['seconds']} |"
        )
        print(f"{info['asset']}: nearest {near['recall']:.3f}, solver {solved['recall']:.3f}", file=sys.stderr)
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"report -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
