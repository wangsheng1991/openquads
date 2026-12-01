#!/usr/bin/env python
"""G2 training and evaluation entry point.

Run without torch:

    python scripts/train_linker.py --baseline-only

That builds the synthetic corpus, builds the training examples, and evaluates the
two geometric linkers — the numbers in docs/G2-DECODER.md come from here, and
they need nothing but the standard library.

Run with torch to add the learned arm:

    python scripts/train_linker.py --epochs 40 --model-out linker.pt

Training uses one corpus seed and evaluation a different one, so the reported
numbers are held out.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openquads.topology import dataset, harness, linkers, synth  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--per-category", type=int, default=8, help="assets per failure mode")
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--test-seed", type=int, default=1)
    parser.add_argument("--width", type=int, default=12, help="shortlist width for the learned arm")
    parser.add_argument("--device", default="cpu", help="torch device for the learned arm, e.g. cuda")
    parser.add_argument("--sigma", type=float, default=0.0, help="anchor position noise")
    parser.add_argument("--spurious", type=int, default=0, help="extra decoy points per asset")
    parser.add_argument("--out", type=Path, default=None, help="write the markdown report here")
    parser.add_argument("--model-out", type=Path, default=None, help="save the trained weights here")
    parser.add_argument(
        "--surface-shortlist",
        action="store_true",
        help="train and evaluate the learned arm on the normal-filtered shortlist",
    )
    parser.add_argument("--baseline-only", action="store_true", help="skip training; geometric arms only")
    parser.add_argument("--dry-run", action="store_true", help="build data, print shapes, evaluate baselines, exit")
    parser.add_argument("--ablate", action="store_true", help="print the scoring-term ablation tables")
    parser.add_argument("--scale", action="store_true", help="print the 2,000-face rows")
    return parser.parse_args(argv)


TERMS = ("W_MEAN", "W_SPREAD", "W_NORMAL", "W_PLANE", "W_DIST")


def ablate(assets) -> str:
    """Drop each term in turn, then keep each term alone. Restores the weights."""
    saved = {name: getattr(linkers, name) for name in TERMS}
    lines = [
        "| removed term | face recall | assets whole | `flat` | `thin-shell` | `close-parts` |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    def cells():
        result = harness.evaluate(assets, harness.solver_linker, with_score=False)
        overall = result["overall"]
        parts = [
            f"{result['by_category'][c]['face_recall']:.2f}"
            for c in ("flat", "thin-shell", "close-parts")
        ]
        return f"{overall['face_recall']:.3f} | {overall['exact_rate']:.2f} | " + " | ".join(parts)

    try:
        lines.append(f"| none (full) | {cells()} |")
        for name in TERMS:
            setattr(linkers, name, 0.0)
            lines.append(f"| `{name}` | {cells()} |")
            setattr(linkers, name, saved[name])
        lines += ["", "| only this term | face recall | `flat` | `thin-shell` | `close-parts` |", "| --- | --- | --- | --- | --- |"]
        for name in TERMS:
            for other in TERMS:
                setattr(linkers, other, 0.0)
            setattr(linkers, name, saved[name])
            result = harness.evaluate(assets, harness.solver_linker, with_score=False)
            parts = [
                f"{result['by_category'][c]['face_recall']:.2f}"
                for c in ("flat", "thin-shell", "close-parts")
            ]
            lines.append(f"| `{name}` alone | {result['overall']['face_recall']:.3f} | " + " | ".join(parts) + " |")
    finally:
        for name, value in saved.items():
            setattr(linkers, name, value)
    return "\n".join(lines)


def scale_table() -> str:
    """The roadmap's 2,000-face tier, on the two shapes that matter."""
    import time

    lines = ["| asset | faces | nearest | solver | solver time |", "| --- | --- | --- | --- | --- |"]
    for label, mesh in (
        ("flat grid 45x45", synth.grid_plane(45, 45)),
        ("two sheets 31x31, 1 cm apart", synth.thin_shell(gap=0.01, rows=31, cols=31)),
    ):
        asset = synth.SyntheticAsset(label, label, mesh)
        nearest = harness.evaluate_asset(asset, harness.nearest_linker, with_score=False)
        start = time.time()
        solved = harness.evaluate_asset(asset, harness.solver_linker, with_score=False)
        elapsed = time.time() - start
        lines.append(
            f"| {label} | {len(mesh.faces):,} | {nearest.matched / nearest.truth_faces:.3f}, "
            f"{'whole' if nearest.exact else 'not whole'} | **{solved.matched / solved.truth_faces:.3f}, "
            f"{'whole' if solved.exact else 'not whole'}** | {elapsed:.1f} s |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_assets = synth.corpus(seed=args.train_seed, per_category=args.per_category)
    test_assets = synth.corpus(seed=args.test_seed, per_category=args.per_category)

    examples = dataset.build(
        train_assets,
        width=args.width,
        sigma=args.sigma,
        spurious=args.spurious,
        seed=args.train_seed,
        surface=args.surface_shortlist,
    )
    print(
        f"corpus: {len(train_assets)} train / {len(test_assets)} held-out assets, "
        f"{len(examples)} examples, "
        f"{sum(len(e.features) for e in examples)} candidate rows, "
        f"{sum(e.positive_count for e in examples)} positives"
    )
    if not examples:
        print("no training examples — nothing to do", file=sys.stderr)
        return 2
    if args.ablate:
        print(ablate(test_assets))
        print()
    if args.scale:
        print(scale_table())
        print()
    if args.dry_run:
        print("dry run: baselines only, no training")
        args.baseline_only = True

    nearest = harness.evaluate(test_assets, harness.nearest_linker, sigma=args.sigma, spurious=args.spurious)
    solved = harness.evaluate(test_assets, harness.solver_linker, sigma=args.sigma, spurious=args.spurious)
    report = harness.to_markdown(solved, nearest)

    if not args.baseline_only:
        from openquads.topology import torch_linker

        model, training = torch_linker.train(
            examples, epochs=args.epochs, lr=args.lr, seed=args.train_seed, device=args.device
        )
        print(
            f"trained {training.parameters} parameters for {training.epochs} epochs: "
            f"loss {training.loss_first} → {training.loss_last}"
        )
        learned = harness.evaluate(
            test_assets,
            torch_linker.linker(
                model, width=args.width, surface=args.surface_shortlist, device=args.device
            ),
            sigma=args.sigma,
            spurious=args.spurious,
        )
        report = harness.to_markdown(learned, solved)
        if args.model_out:
            args.model_out.parent.mkdir(parents=True, exist_ok=True)
            torch_linker.save(model, str(args.model_out))
            print(f"weights → {args.model_out}")

    print()
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"report → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
