"""Command line entry point: ``quadsmith score``, ``quadsmith compare``, ``quadsmith samples``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import compare, score
from .mesh import broken_mesh, quad_cube, quad_grid, read_mesh, tri_cube, write_mesh


def _fmt_pillars(scored: dict) -> list[str]:
    s = scored["score"]
    return [
        f"  topology     {s['topology']:6.1f}    quads {scored['quads']}/{scored['faces']}",
        f"  geometry     {s['geometry']:6.1f}    non-planar quads {scored['measurements']['ratios']['nonplanar_quad_ratio']:.1%}",
        f"  editability  {s['editability']:6.1f}    closed strips {scored['strips']['strips_closed']}/{scored['strips']['strips']}",
        f"  texture      {s['texture']:6.1f}    atlas coverage {scored['uv']['coverage']:.1%}",
        f"  composite    {s['composite']:6.1f}",
    ]


def cmd_score(args: argparse.Namespace) -> int:
    mesh = read_mesh(args.mesh)
    scored = score.assess(mesh)
    counts = scored["measurements"]["counts"]
    shells = "shell" if counts["shells"] == 1 else "shells"
    print(f"{args.mesh}")
    print(
        f"  {counts['vertices']} vertices · {counts['faces']} faces · {counts['edges']} edges · "
        f"{counts['shells']} {shells} ({counts['shells_closed']} closed) · "
        f"boundary edges {counts['boundary_edges']} · non-manifold edges {counts['nonmanifold_edges']}"
    )
    for line in _fmt_pillars(scored):
        print(line)
    if args.json:
        Path(args.json).write_text(json.dumps(scored, indent=2), encoding="utf-8")
        print(f"  wrote {args.json}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    result = compare.run(args.manifest)
    markdown = compare.to_markdown(result)
    if args.md:
        Path(args.md).write_text(markdown, encoding="utf-8")
        print(f"wrote {args.md}")
    else:
        print(markdown)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    summary = result["summary"]
    if summary.get("items"):
        print(
            f"ours {summary['ours_mean']['composite']} vs {result['baseline_label']} "
            f"{summary['baseline_mean']['composite']} · "
            f"wins {summary['wins']} / ties {summary['ties']} / losses {summary['losses']}"
        )
    return 0


def cmd_samples(args: argparse.Namespace) -> int:
    target = Path(args.directory)
    target.mkdir(parents=True, exist_ok=True)
    fixtures = {
        "quad-cube.obj": quad_cube(),
        "tri-cube.obj": tri_cube(),
        "quad-grid.obj": quad_grid(),
        "broken-quad-cube.obj": broken_mesh(),
    }
    for name, mesh in fixtures.items():
        write_mesh(mesh, target / name)
        print(f"wrote {target / name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quadsmith",
        description="Measure and compare quad-mesh assets: topology, editability, UV usage.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="score one OBJ/PLY mesh")
    p_score.add_argument("mesh")
    p_score.add_argument("--json", help="write the full scorecard record here")
    p_score.set_defaults(func=cmd_score)

    p_compare = sub.add_parser("compare", help="score ours against a baseline from a manifest")
    p_compare.add_argument("manifest")
    p_compare.add_argument("--md", help="write the markdown scorecard here")
    p_compare.add_argument("--json", help="write the raw comparison record here")
    p_compare.set_defaults(func=cmd_compare)

    p_samples = sub.add_parser("samples", help="write the synthetic fixtures used by the tests")
    p_samples.add_argument("directory")
    p_samples.set_defaults(func=cmd_samples)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
