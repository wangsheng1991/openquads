#!/usr/bin/env python
"""Can the decoder invent a layout from sampled centroids? No — here is the check.

    python scripts/quad_from_points.py --mesh assets/real/duck_quad.ply
    python scripts/quad_from_points.py --mesh assets/real/duck_quad.ply --mode relax

docs/QUAD-LAYER.md quotes two numbers from this: area-uniform centroids at the
true budget give 0.046 face recall on the artist duck (353 shells), and six
rounds of moving each centroid onto the mean of its four corners — the solver's
own objective used as a fixed point — do not move at all.

Keeping the failure runnable is the point. If a later change to the linker makes
this work, the page that says "a layout has to be predicted" has to change too.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openquads import score as scorecard  # noqa: E402
from openquads.mesh import read_mesh  # noqa: E402
from openquads.topology import linkers  # noqa: E402
from openquads.topology.anchors import Anchors, _normalise, _vertex_normals  # noqa: E402
from openquads.topology.assemble import assemble  # noqa: E402
from openquads.topology.harness import _compare  # noqa: E402


def sample_centroids(mesh, budget: int, seed: int = 0):
    """`budget` area-uniform points on the surface, one per stratified slice."""
    rng = random.Random(seed)
    tris, cumulative = [], []
    running = 0.0
    for face in mesh.faces:
        for i in range(1, len(face) - 1):
            tri = (face[0], face[i], face[i + 1])
            a, b, c = (mesh.vertices[k] for k in tri)
            ux, uy, uz = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
            vx, vy, vz = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
            nx, ny, nz = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
            area = 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)
            running += area
            tris.append((tri, (nx, ny, nz)))
            cumulative.append(running)
    total = running or 1.0
    points, normals = [], []
    for k in range(budget):
        target = (k + rng.random()) / budget * total
        lo, hi = 0, len(cumulative) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cumulative[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        tri, normal = tris[lo]
        r1, r2 = rng.random(), rng.random()
        s = math.sqrt(r1)
        w0, w1, w2 = 1 - s, s * (1 - r2), s * r2
        a, b, c = (mesh.vertices[i] for i in tri)
        points.append(tuple(w0 * a[axis] + w1 * b[axis] + w2 * c[axis] for axis in range(3)))
        normals.append(_normalise(normal))
    return tuple(points), tuple(normals)


def run(mesh, budget: int, mode: str, rounds: int, width: int) -> dict:
    points = tuple(mesh.vertices)
    normals = _vertex_normals(mesh)
    centroids, centroid_normals = sample_centroids(mesh, budget)
    best = None
    for step in range(rounds + 1):
        anchors = Anchors(points=points, point_normals=normals, centroids=centroids,
                          centroid_normals=centroid_normals, truth=())
        candidates = linkers.solver(anchors, k=4, width=width)
        assembly = assemble(list(points), candidates)
        matched, _, truth = _compare(assembly.mesh.faces, mesh.faces)
        counts = scorecard.assess(assembly.mesh)["measurements"]["counts"]
        composite = scorecard.assess(assembly.mesh)["score"]["composite"]
        record = {
            "step": step,
            "recall": matched / truth,
            "built": assembly.built,
            "shells": counts["shells"],
            "boundary_edges": counts["boundary_edges"],
            "composite": composite,
            "rejected": dict(sorted(assembly.rejected.items(), key=lambda item: -item[1])[:2]),
            "assembly": assembly,
            "candidates": candidates,
        }
        print(f"  step {step}: recall {record['recall']:.3f} · built {record['built']} · "
              f"shells {record['shells']} · boundary {record['boundary_edges']} · "
              f"composite {record['composite']:.1f} · {record['rejected']}")
        if best is None or record["recall"] > best["recall"]:
            best = record
        if mode != "relax":
            break
        moved = []
        for face in candidates:
            if len(face) == 4:
                moved.append(tuple(sum(points[i][axis] for i in face) / 4 for axis in range(3)))
            else:
                moved.append(None)
        centroids = tuple(old if new is None else new for old, new in zip(centroids, moved))
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mesh", default="assets/real/duck_quad.ply")
    parser.add_argument("--budget", type=int, default=0, help="centroids to place; 0 is the mesh's own face count")
    parser.add_argument("--mode", choices=["uniform", "relax"], default="uniform")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--width", type=int, default=12)
    args = parser.parse_args(argv)

    mesh = read_mesh(args.mesh)
    budget = args.budget or len(mesh.faces)
    print(f"{args.mesh}: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces, budget {budget}, mode {args.mode}")
    best = run(mesh, budget, args.mode, args.rounds, args.width)
    print(f"best of {args.rounds + 1 if args.mode == 'relax' else 1}: recall {best['recall']:.3f} "
          f"with {best['shells']} shells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
