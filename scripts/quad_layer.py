#!/usr/bin/env python
"""Give a real download the quad layer it does not ship.

    python scripts/quad_layer.py --model Hunyuan3D-2.1 \
        --prompt A_photograph_of_a_portrait_of_a_statue_of_a_pharaoh_wearing_steampunk_glasses \
        --md /tmp/quad.md --svg /tmp/quad.svg

Or on a file you already have:

    python scripts/quad_layer.py --mesh /tmp/pharaoh.glb --obj /tmp/pharaoh.obj

The arena corpus is MIT and is never kept: a file downloaded here is measured and
deleted, and what this writes is our own output plus its numbers
(docs/COMPLIANCE.md §4).

What the numbers have to answer, in this order:

1. **Does the surface survive?** Pairing a quad replaces two triangles with one
   flat face, so it can only lose area where the two triangles were bent. That
   loss is printed, not assumed to be zero.
2. **Did the file become a quad mesh?** Quads over output faces, and how many
   triangles were left without a partner.
3. **Did it stay a mesh an artist can use?** Shells, boundary edges and
   non-manifold edges before and after — pairing cannot fix what it inherits,
   and saying so is the point.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))
sys.path.insert(0, str(_HERE))

from arena_baseline import DATASET  # noqa: E402
from openquads.mesh import Mesh, Vec3, read_mesh, write_mesh  # noqa: E402
from openquads.metrics import measure  # noqa: E402
from openquads.topology import pairing  # noqa: E402


def surface_area(mesh: Mesh) -> float:
    """Newell's area per face — works for triangles and quads alike."""
    total = 0.0
    for face in mesh.faces:
        nx = ny = nz = 0.0
        n = len(face)
        for i in range(n):
            a = mesh.vertices[face[i]]
            b = mesh.vertices[face[(i + 1) % n]]
            nx += (a[1] - b[1]) * (a[2] + b[2])
            ny += (a[2] - b[2]) * (a[0] + b[0])
            nz += (a[0] - b[0]) * (a[1] + b[1])
        total += 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)
    return total


def measure_mesh(mesh: Mesh) -> dict:
    counts = measure(mesh)["counts"]
    return {
        "faces": counts["faces"],
        "vertices": counts["vertices"],
        "shells": counts["shells"],
        "shells_closed": counts["shells_closed"],
        "boundary_edges": counts["boundary_edges"],
        "nonmanifold_edges": counts["nonmanifold_edges"],
        "area": surface_area(mesh),
    }


def fetch_arena(model: str, prompt: str, workdir: Path) -> Path:
    name = f"{model}/{prompt}.glb"
    url = f"{DATASET}/outputs/{urllib.parse.quote(name)}"
    local = workdir / f"{model}-{prompt[:40]}.glb"
    request = urllib.request.Request(url, headers={"User-Agent": "openquads-quad-layer"})
    with urllib.request.urlopen(request, timeout=300) as response:
        local.write_bytes(response.read())
    return local


def to_markdown(row: dict) -> str:
    return "\n".join(
        [
            "| download | triangles in | faces out | quads | quad share | area lost | shells | boundary | non-manifold |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            f"| `{row['model']}` | {row['before']['faces']:,} | {row['after']['faces']:,} | "
            f"{row['quads']:,} | {row['quad_share']:.1%} | {row['area_lost']:+.2%} | "
            f"{row['before']['shells']} → {row['after']['shells']} | "
            f"{row['before']['boundary_edges']} → {row['after']['boundary_edges']} | "
            f"{row['before']['nonmanifold_edges']} → {row['after']['nonmanifold_edges']} |",
        ]
    ) + "\n"


def _to_z_up(mesh: Mesh) -> Mesh:
    """glTF is Y-up; the SVG renderer is Z-up. Swap once, not per panel."""
    return Mesh(
        vertices=[(x, -z, y) for (x, y, z) in mesh.vertices],
        faces=list(mesh.faces),
        source=mesh.source,
    )


def _crop(mesh: Mesh, centre: Vec3, radius: float) -> Mesh:
    """The faces near one point, reindexed — a patch big enough to read the pattern."""
    keep = []
    for face in mesh.faces:
        cx = sum(mesh.vertices[i][0] for i in face) / len(face)
        cy = sum(mesh.vertices[i][1] for i in face) / len(face)
        cz = sum(mesh.vertices[i][2] for i in face) / len(face)
        if (cx - centre[0]) ** 2 + (cy - centre[1]) ** 2 + (cz - centre[2]) ** 2 <= radius * radius:
            keep.append(face)
    remap: dict[int, int] = {}
    vertices: list[Vec3] = []
    faces = []
    for face in keep:
        new = []
        for index in face:
            if index not in remap:
                remap[index] = len(vertices)
                vertices.append(mesh.vertices[index])
            new.append(remap[index])
        faces.append(tuple(new))
    return Mesh(vertices=vertices, faces=faces, source=mesh.source)


def figure(before: Mesh, after: Mesh, row: dict, path: Path) -> None:
    """One patch, two wireframes: the download's triangles and our quads.

    Only wireframes are drawn, not a shaded body: 40,000 filled polygons make a
    3 MB SVG, and the whole point of this figure is the pattern of edges. The
    shaded view of the same download is `figures/arena-hunyuan3d-21.png`.
    """
    import make_figures as fig

    lo = [min(v[i] for v in before.vertices) for i in range(3)]
    hi = [max(v[i] for v in before.vertices) for i in range(3)]
    diagonal = math.dist(lo, hi)

    # The patch is centred on the largest face: big faces sit where the surface is
    # wide and gentle, and that is where a wireframe can be read without a hairball.
    def perimeter(face):
        return sum(
            math.dist(before.vertices[face[i]], before.vertices[face[(i + 1) % len(face)]])
            for i in range(len(face))
        )

    widest = max(before.faces, key=perimeter)
    centre = tuple(sum(before.vertices[i][axis] for i in widest) / len(widest) for axis in range(3))
    radius = diagonal * 0.09
    patches = [
        (_crop(before, centre, radius), "the download", fig.BAD,
         f"{row['before']['faces']:,} triangles · 0 quads"),
        (_crop(after, centre, radius), "after pairing", fig.GOOD,
         f"{row['after']['faces']:,} faces · {row['quads']:,} quads"),
    ]

    width, height = 900.0, 470.0
    body = [
        fig._text(36, 42, "The same download, with its diagonals taken out", size=23, weight="700"),
        fig._text(36, 66, f"{row['model']} · one photo prompt · one patch of the surface, "
                          f"wireframed, before and after", size=13, fill=fig.MUTED),
        fig._text(36, 88, f"{row['quads']:,} of {row['after']['faces']:,} faces come out quads, for "
                          f"{row['area_lost']:+.2%} of the surface; shells, boundary and non-manifold "
                          f"edges pass through unchanged.", size=13, fill=fig.MUTED),
    ]
    for index, (mesh, title, accent, caption) in enumerate(patches):
        x = 36.0 + index * 432.0
        body.append(f'<rect x="{x}" y="112" width="414" height="270" rx="14" fill="#f6f8fa" stroke="{fig.FAINT}"/>')
        body.append(fig.render_wireframe(mesh, x=x + 8, y=120, size=254, colour="#39424b",
                                         azimuth=-1.5, elevation=0.18, width_near=1.2,
                                         width_far=0.7, opacity_near=0.95, opacity_far=0.35))
        quads = sum(1 for face in mesh.faces if len(face) == 4)
        body.append(fig._text(x + 272, 160, title, size=16, weight="600", fill=accent))
        body.append(fig._text(x + 272, 184, f"{len(mesh.faces):,} faces", size=12, fill=fig.MUTED))
        body.append(fig._text(x + 272, 204, f"{quads:,} quads", size=12, fill=fig.MUTED))
        body.append(fig._text(x + 272, 224, f"{quads / max(1, len(mesh.faces)):.0%} of this patch",
                              size=12, fill=fig.MUTED))
        body.append(fig._text(x + 8, 404, caption, size=13, weight="600", fill=accent))
    body.append(fig._text(36, height - 22, "Source: 3D Arena corpus (MIT), downloaded for this "
                                           "measurement and deleted · our output is not committed.",
                          size=12, fill=fig.MUTED))
    path.write_text(fig._svg(width, height, "".join(body)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mesh", type=Path, help="a triangle mesh on disk (GLB, PLY, OBJ)")
    parser.add_argument("--model", default="Hunyuan3D-2.1")
    parser.add_argument("--prompt", default="A_photograph_of_a_portrait_of_a_statue_of_a_pharaoh_wearing_steampunk_glasses")
    parser.add_argument("--obj", type=Path, help="write our quad mesh here")
    parser.add_argument("--svg", type=Path, help="write the before/after figure here")
    parser.add_argument("--md", type=Path, help="write the one-row markdown table here")
    parser.add_argument("--json", type=Path, help="write the raw numbers here")
    parser.add_argument("--max-angle", type=float, default=0.5)
    parser.add_argument("--min-quality", type=float, default=0.15)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        if args.mesh:
            source = args.mesh
        else:
            source = fetch_arena(args.model, args.prompt, Path(tmp))
        before = _to_z_up(read_mesh(source))
        result = pairing.pair(before, max_angle_cos=args.max_angle, min_quality=args.min_quality)
        after = result.mesh
        row = {
            "model": args.model if not args.mesh else source.name,
            "prompt": args.prompt,
            "before": measure_mesh(before),
            "after": measure_mesh(after),
            "triangles_in": result.triangles_in,
            "candidates": result.candidates,
            "quads": result.quads,
            "leftover": result.leftover,
            "quad_share": result.face_share,
        }
        row["area_lost"] = (row["after"]["area"] - row["before"]["area"]) / row["before"]["area"]

        if args.obj:
            write_mesh(after, args.obj)
            print(f"wrote {args.obj} ({result.quads:,} quads)")
        if args.svg:
            figure(before, after, row, args.svg)
            print(f"wrote {args.svg}")
        if args.json:
            args.json.write_text(json.dumps(row, indent=2))
        markdown = to_markdown(row)
        if args.md:
            args.md.write_text(markdown)
        print(markdown, end="")
        source.unlink(missing_ok=True) if not args.mesh else None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
