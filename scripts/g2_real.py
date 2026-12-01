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

from openquads.mesh import Mesh, read_mesh, write_mesh  # noqa: E402
from openquads.topology.assemble import assemble  # noqa: E402
from openquads.topology import harness  # noqa: E402


@dataclass
class Asset:
    name: str
    category: str
    mesh: Mesh


def quad_only(mesh: Mesh) -> Mesh:
    faces = [face for face in mesh.faces if len(face) == 4]
    return Mesh(vertices=list(mesh.vertices), faces=faces, source=mesh.source)


def _mean_edge(mesh: Mesh) -> float:
    lengths = []
    for face in mesh.faces:
        n = len(face)
        for i in range(n):
            a = mesh.vertices[face[i]]
            b = mesh.vertices[face[(i + 1) % n]]
            lengths.append(sum((a[k] - b[k]) ** 2 for k in range(3)) ** 0.5)
    return (sum(lengths) / len(lengths)) if lengths else 1.0


def _diagonal(mesh: Mesh) -> float:
    if not mesh.vertices:
        return 1.0
    lows = [min(v[axis] for v in mesh.vertices) for axis in range(3)]
    highs = [max(v[axis] for v in mesh.vertices) for axis in range(3)]
    return sum((highs[axis] - lows[axis]) ** 2 for axis in range(3)) ** 0.5 or 1.0


def report(
    path: Path,
    *,
    limit: int | None,
    quads_only: bool,
    width: int = 12,
    noise: float = 0.0,
    decoys: int = 0,
    noise_rel: str = "edge",
    noise_mode: str = "independent",
    noise_target: str = "both",
    export: Path | None = None,
) -> dict:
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
    reference = _mean_edge(mesh) if noise_rel == "edge" else _diagonal(mesh)
    sigma = noise * reference
    rows = {}
    def solver_linker(anchors):
        from openquads.topology import linkers

        return linkers.solver(anchors, k=4, width=width)

    if sigma and noise_mode == "consistent":
        import random

        from openquads.mesh import Mesh as _Mesh
        from openquads.topology import anchors as _anchors

        rng = random.Random(0)
        jittered = [
            tuple(c + rng.gauss(0.0, sigma) for c in vertex) for vertex in mesh.vertices
        ]
        noisy = _Mesh(vertices=jittered, faces=list(mesh.faces))
        base = _anchors.extract(noisy)
        assembly = {}

        def evaluate(linker, _base=base):
            candidates = linker(_base)
            built = assemble(list(_base.points), candidates)
            matched = sum(1 for face in _base.truth if frozenset(face) in {frozenset(f) for f in built.mesh.faces})
            return matched, len(_base.truth), built

        for label, linker in (("nearest", harness.nearest_linker), ("solver", solver_linker)):
            start = time.time()
            matched, truth, built = evaluate(linker)
            rows[label] = {
                "recall": round(matched / truth, 4) if truth else 0.0,
                "matched": matched,
                "truth": truth,
                "built": built.built,
                "exact": matched == truth and built.built == truth,
                "seconds": round(time.time() - start, 1),
            }
        return {
            "asset": path.name,
            "faces": total_faces,
            "quads": quads,
            "quad_ratio": round(quads / total_faces, 4) if total_faces else 0.0,
            "scored_faces": len(asset.mesh.faces),
            "sigma": round(sigma, 5),
            "noise_target": noise_target,
            "decoys": decoys,
            "arms": rows,
        }

    for label, linker in (("nearest", harness.nearest_linker), ("solver", solver_linker)):
        start = time.time()
        result = harness.evaluate_asset(
            asset,
            linker,
            sigma=sigma,
            spurious=decoys,
            with_score=False,
            with_mesh=label == "solver" and export is not None,
            noise_target=noise_target,
        )
        if label == "solver" and result.mesh is not None:
            target = Path(export) / f"{path.stem}_solver.obj"
            target.parent.mkdir(parents=True, exist_ok=True)
            write_mesh(result.mesh, target)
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
        "sigma": round(sigma, 5),
        "noise_target": noise_target,
        "decoys": decoys,
        "arms": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=None, help="score the first N faces only")
    parser.add_argument("--quads-only", action="store_true", help="score only the quad faces")
    parser.add_argument("--width", type=int, default=12, help="shortlist width for the subset search")
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="positional noise as a fraction of the mean edge length (or of the bbox "
        "diagonal with --noise-rel bbox), e.g. 0.02",
    )
    parser.add_argument(
        "--noise-rel",
        choices=("edge", "bbox"),
        default="edge",
        help="what the noise fraction is relative to",
    )
    parser.add_argument(
        "--noise-mode",
        choices=("independent", "consistent"),
        default="independent",
        help="independent: vertices and centroids are perturbed separately (what a "
        "generator that predicts both does); consistent: centroids are recomputed from "
        "the perturbed vertices, so the mean constraint still holds exactly",
    )
    parser.add_argument(
        "--noise-target",
        choices=("both", "vertices", "centroids"),
        default="both",
        help="which half of the input carries the noise: vertices, centroids, or both "
        "(ignored with --noise-mode consistent, where centroids are recomputed)",
    )
    parser.add_argument("--decoys", type=int, default=0, help="extra unrelated points per asset")
    parser.add_argument(
        "--export",
        type=Path,
        default=None,
        help="write each solver rebuild as <asset>_solver.obj here, so the card can score it",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    lines = [
        "# G2 on real assets",
        "",
        "Connectivity stripped, anchors kept, faces rebuilt. `recall` counts exact",
        "face-set matches against the original layout.",
        "",
        "| asset | faces | quad ratio | scored | noise σ | nearest | solver | solver s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for path in args.assets:
        info = report(
            path,
            limit=args.limit,
            quads_only=args.quads_only,
            width=args.width,
            noise=args.noise,
            decoys=args.decoys,
            noise_rel=args.noise_rel,
            noise_mode=args.noise_mode,
            noise_target=args.noise_target,
            export=args.export,
        )
        near = info["arms"]["nearest"]
        solved = info["arms"]["solver"]
        lines.append(
            f"| {info['asset']} | {info['faces']} | {info['quad_ratio']:.2f} | {info['scored_faces']} | "
        f"σ={info['sigma']} ({args.noise_rel}, {args.noise_mode}, {args.noise_target}) | "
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
