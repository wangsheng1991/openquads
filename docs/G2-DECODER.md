# G2 — the decoder experiment

**Question.** If a generator hands us *correct* anchors — one point per vertex with
its normal, one point per face centroid with the face normal, and a face budget —
can we recover the quad connectivity? Everything downstream of the image encoder
depends on the answer, so it is tested before any model is trained on real data.

**Why centroids.** "The four nearest points to a location" is a spatial question.
On a folded cloth, or on two parts 2 cm apart, the four nearest points belong to
two different surfaces. A centroid carries a surface claim that proximity does
not — this is what QuadLink (arXiv 2605.16813) conditions on, and what our
`thin-shell` and `close-parts` categories are built to break.

This document is the gate record for roadmap steps 2a, 2b and 2c. Every number
below was produced by `scripts/train_linker.py` on this repository, on a held-out
corpus (train seed 0, evaluate seed 1): 48 assets, 6–12 faces and 8–24 points each,
404 faces in total.

## The rig

Six procedural quad categories, each a different failure mode
(`src/openquads/topology/synth.py`):

| category | what it stresses |
| --- | --- |
| `flat` | regular grid — where proximity works, and where the centroid identity decides between equivalent quads |
| `closed-box` | valence-3 corners, six flat faces |
| `curved-tube` | curvature, two boundary rings |
| `thin-shell` | two parallel sheets 1 cm apart, laterally offset: the impostor corner is nearer than the true one |
| `thin-rod` | anisotropy: a 3–4 m rod 10 cm wide |
| `close-parts` | a big box with a small one bolted alongside: on the big face the true corners are 0.7 away and the small part's corners are 0.07 away |

They are a stress rig, not a quality benchmark. Real assets arrive in G3; see
[docs/COMPLIANCE.md](COMPLIANCE.md) for why we cannot borrow a commercial corpus.

## The three arms

1. **`nearest`** — the four closest points. The reference line. On a flat grid it
   is exactly right, which is why it is not a straw man.
2. **`solver`** — surface-aware shortlist (the eight nearest points whose normals
   face the way the centroid faces), then an exhaustive four-subset search scored
   by `centroid == mean(corners)`, distance spread, normal agreement and
   out-of-plane offset. Pure geometry, no training.
3. **`torch_linker`** — a 5→64→64→1 MLP over the five scale-normalised pair
   features, trained with pointwise BCE on shortlisted candidates.

## Measured (held-out, 48 assets, exact face-set match)

| condition | arm | face recall | exact assets | acceptance |
| --- | --- | --- | --- | --- |
| clean | nearest | 0.663 | 0.67 | 0.93 |
| clean | **solver** | **1.000** | **1.00** | 1.00 |
| noise σ=0.005 | nearest | 0.584 | 0.50 | 0.88 |
| noise σ=0.005 | **solver** | **1.000** | **1.00** | 1.00 |
| noise σ=0.02 | nearest | 0.564 | 0.50 | 0.88 |
| noise σ=0.02 | **solver** | **0.980** | 0.83 | 1.00 |
| 4 decoy points | nearest | 0.307 | 0.00 | 0.88 |
| 4 decoy points | **solver** | **0.980** | 0.83 | 1.00 |
| σ=0.01 + 4 decoys | nearest | 0.250 | 0.00 | 0.89 |
| σ=0.01 + 4 decoys | **solver** | **0.663** | 0.17 | 1.00 |

Per category, clean, solver: 1.000 recall and 1.00 exact rate in all six.
Per category, clean, nearest: 1.000 in `flat`, `closed-box`, `curved-tube` and
`thin-rod`; **0.000 in `thin-shell`** and **0.250 in `close-parts`** — the two
failures the rig was built to produce, and the two it produces.

That is the whole argument for centroids in one table: proximity alone is
perfect on the four easy families and zero on the fold.

## Gate results

| step | threshold | measured | verdict |
| --- | --- | --- | --- |
| 2a. clean anchors | ≥ 98% faces recovered on unseen assets | 100.0% (48/48 assets exact) | **pass** |
| 2b. perturbed anchors | thin-shell ≥ 90% while the mean stays high | 100.0% at σ≤0.005; 87.5% at σ=0.02 | **pass at σ≤0.005, fail at σ=0.02** |
| 2c. anchor ablation | centroid coordinates must earn their keep | dropping the `centroid == mean(corners)` term drops `flat` from 1.00 to 0.56 | **pass** |

2b's honest reading: the fold survives noise up to σ = 0.005 (1% of a cell) and
starts to fray at σ = 0.02, where 2 of 8 thin-shell assets come out with one face
wrong. Decoys plus noise together are the real weakness — 0.663 recall — because
a jittered duplicate can beat the true corner into the eight-candidate shortlist.

### Ablations (clean, solver)

| removed term | face recall | exact rate | what breaks |
| --- | --- | --- | --- |
| none (full) | 1.000 | 1.00 | — |
| `W_MEAN` (`centroid == mean(corners)`) | 0.921 | 0.83 | `flat` 1.00 → 0.56 |
| `W_SPREAD` (equidistant corners) | 1.000 | 1.00 | nothing on this rig |
| `W_NORMAL` (normal agreement) | 1.000 | 1.00 | nothing on this rig |
| `W_PLANE` (out-of-plane offset) | 1.000 | 1.00 | nothing on this rig |
| normal-filtered shortlist → distance-only | 0.980 | 0.83 | `close-parts` 1.00 → 0.92 with 0 exact assets |

Two conclusions, both uncomfortable and both worth writing down:

1. Once the shortlist is restricted to points facing the centroid's way, the
   search space is small enough that almost any scoring term recovers the clean
   rig. **The shortlist is the decision, not the score.**
2. Only the centroid-mean term is load-bearing, and only on `flat` — the regular
   grid, which is the most common real topology. Alternative four-subsets of a
   grid have near-identical spread, plane offset and normal agreement; the
   centroid identity is what tells them apart.

## What is not verified

- **The learned arm has never run.** This machine has no torch wheel for
  Python 3.13 on macOS x86_64, so `src/openquads/topology/torch_linker.py` and
  `scripts/train_linker.py` without `--baseline-only` are written but unexecuted.
  Nothing in this document claims a learned result. The CI runs the baseline
  path only.
- **Normals are exact.** Real generators give noisy normals and the normal filter
  is the strongest single component here; expect 2b to get materially worse
  before G3.
- **Tiny assets.** 6–12 faces each; the roadmap's 2,000-face tier is untested, and
  the exhaustive four-subset search is `C(8,4) = 70` calls per face regardless of mesh
  size, so it scales, but that is an argument, not a measurement.
- **No real scan or artist asset has been through this pipeline.** The rig is
  synthetic by construction, for the licensing reasons in `COMPLIANCE.md`.

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/train_linker.py --baseline-only                  # the table above
python scripts/train_linker.py --baseline-only --sigma 0.02
python scripts/train_linker.py --baseline-only --spurious 4
python scripts/train_linker.py --epochs 40 --model-out linker.pt  # needs torch
python -m pytest                                                # 68 tests, no GPU
```

The markdown written by `--out` is `docs/G2-DECODER.md`'s tables, regenerated
from the same code path, so the numbers cannot drift away from the implementation.
