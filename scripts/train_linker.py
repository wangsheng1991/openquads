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

from openquads.topology import dataset, harness, synth  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--per-category", type=int, default=8, help="assets per failure mode")
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--test-seed", type=int, default=1)
    parser.add_argument("--width", type=int, default=12, help="shortlist width for the learned arm")
    parser.add_argument("--sigma", type=float, default=0.0, help="anchor position noise")
    parser.add_argument("--spurious", type=int, default=0, help="extra decoy points per asset")
    parser.add_argument("--out", type=Path, default=None, help="write the markdown report here")
    parser.add_argument("--model-out", type=Path, default=None, help="save the trained weights here")
    parser.add_argument("--baseline-only", action="store_true", help="skip training; geometric arms only")
    parser.add_argument("--dry-run", action="store_true", help="build data, print shapes, evaluate baselines, exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_assets = synth.corpus(seed=args.train_seed, per_category=args.per_category)
    test_assets = synth.corpus(seed=args.test_seed, per_category=args.per_category)

    examples = dataset.build(
        train_assets, width=args.width, sigma=args.sigma, spurious=args.spurious, seed=args.train_seed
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
    if args.dry_run:
        print("dry run: baselines only, no training")
        args.baseline_only = True

    nearest = harness.evaluate(test_assets, harness.nearest_linker, sigma=args.sigma, spurious=args.spurious)
    solved = harness.evaluate(test_assets, harness.solver_linker, sigma=args.sigma, spurious=args.spurious)
    report = harness.to_markdown(solved, nearest)

    if not args.baseline_only:
        from openquads.topology import torch_linker

        model, training = torch_linker.train(examples, epochs=args.epochs, lr=args.lr, seed=args.train_seed)
        print(
            f"trained {training.parameters} parameters for {training.epochs} epochs: "
            f"loss {training.loss_first} → {training.loss_last}"
        )
        learned = harness.evaluate(
            test_assets,
            torch_linker.linker(model),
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
