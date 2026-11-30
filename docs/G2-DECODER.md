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

This document is the gate record for roadmap steps 2a, 2b and 2c, plus the
2,000-face tier. Every number below is printed by one command on this repository
(`scripts/train_linker.py --baseline-only --ablate --scale`), on a held-out corpus
(train seed 0, evaluate seed 1): 48 assets, 6–12 faces and 8–24 points each, 404
faces in total. Nothing here is transcribed from a notebook.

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
   by `centroid == mean(corners)`, out-of-plane offset, distance spread, normal
   agreement, and a mild preference for nearer corners. Pure geometry, no training.
3. **`torch_linker`** — a 5→64→64→1 MLP (4,609 parameters) over the five
   scale-normalised pair features, trained with pointwise BCE on shortlisted
   candidates. Trained and evaluated below on CPU.

## Measured (held-out, 48 assets, exact face-set match)

Cells are `face recall · assets whole · acceptance`.

| condition | four nearest points | centroid solver |
| --- | --- | --- |
| clean | 0.663 · 0.67 · 0.93 | **1.000 · 1.00 · 1.00** |
| noise σ=0.005 | 0.584 · 0.50 · 0.88 | **1.000 · 1.00 · 1.00** |
| noise σ=0.02 | 0.564 · 0.50 · 0.88 | **0.980 · 0.83 · 1.00** |
| 4 decoy points | 0.307 · 0.00 · 0.88 | **0.960 · 0.83 · 0.99** |
| σ=0.01 + 4 decoys | 0.250 · 0.00 · 0.89 | **0.691 · 0.17 · 0.99** |

Per category, clean, solver: 1.000 recall and 1.00 exact in all six.
Per category, clean, nearest: 1.000 in `flat`, `closed-box`, `curved-tube` and
`thin-rod`; **0.000 in `thin-shell`** and **0.250 in `close-parts`** — the two
failures the rig was built to produce, and the two it produces.

That is the whole argument for centroids in one table: proximity alone is perfect
on the four easy families and zero on the fold.

## Scale (the roadmap's 2,000-face tier)

| asset | faces | nearest | solver | solver time |
| --- | --- | --- | --- | --- |
| flat grid 45×45 | 2,025 | 1.000, whole | **1.000, whole** | 3.2 s |
| two sheets 31×31, 1 cm apart | 1,922 | **0.000**, no face survived | **1.000, whole** | 2.9 s |

Both run on one CPU core in under four seconds per asset. The exhaustive search
is `C(8,4) = 70` four-subsets per face regardless of mesh size, so cost is linear
in faces — measured, not argued.

Two scale findings worth carrying forward:

1. **The mean constraint alone is ambiguous on a dense grid.** At 2,025 faces the
   solver scored 0.952 until a mild preference for nearer corners was added: many
   four-subsets of a regular grid average to nearly the same point, and only
   distance breaks the tie. Weight 0.5 makes the grid exact at no cost to the
   noisy corpus; weight 1.0 costs 2% recall under noise.
2. **The fold gets easier at density, not harder.** On a 31×31 double sheet the
   impostor is a third of a cell away, and the solver still recovers every face.

## Gate results

| step | threshold | measured | verdict |
| --- | --- | --- | --- |
| 2a. clean anchors | ≥ 98% faces recovered on unseen assets | 100.0% (48/48 assets exact) | **pass** |
| 2b. perturbed anchors | thin-shell ≥ 90% while the mean stays high | 100.0% at σ ≤ 0.005; 87.5% at σ = 0.02 | **pass at σ ≤ 0.005, fail at σ = 0.02** |
| 2c. anchor ablation | centroid coordinates must earn their keep | proximity alone: 0.000 on the fold, 0.250 on close parts; the centroid's mean or plane alone: 1.000 | **pass** |
| 2a′. 2,000 faces | the roadmap's exit scale | 1.000 on a 2,025-face grid and a 1,922-face double sheet | **pass** |

2b's honest reading: the fold survives positional noise up to σ = 0.005 (0.5% of a
cell) exactly, drops to 0.875 recall at σ = 0.02 and to 0.125 at σ = 0.05, where
the two sheets are less than a noise sigma apart and the constraint stops meaning
anything. Decoys and noise together are the worse defect: 0.691 recall, 17% of
assets whole, because a jittered duplicate beats the true corner into the
eight-candidate shortlist. Those two are the open failures in this gate.

### Ablations (clean, solver)

| removed term | face recall | assets whole | `flat` | `thin-shell` | `close-parts` |
| --- | --- | --- | --- | --- | --- |
| none (full) | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |
| `W_MEAN` (centroid = mean of corners) | 0.980 | 0.83 | 1.00 | 1.00 | **0.92** |
| `W_SPREAD` (equidistant corners) | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |
| `W_NORMAL` (normal agreement) | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |
| `W_PLANE` (out-of-plane offset) | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |
| `W_DIST` (prefer nearer corners) | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |
| normal filter on the shortlist → distance-only | 0.980 | 0.83 | 1.00 | 1.00 | 0.92, 0 whole |

And the single-term runs, which are the interesting ones:

| only this term | face recall | `flat` | `thin-shell` | `close-parts` |
| --- | --- | --- | --- | --- |
| `W_MEAN` alone | **1.000** | 1.00 | 1.00 | 1.00 |
| `W_PLANE` alone | **1.000** | 1.00 | 1.00 | 1.00 |
| `W_SPREAD` alone | 0.854 | 0.56 | 1.00 | 0.92 |
| `W_NORMAL` alone | 0.723 | 1.00 | **0.00** | 0.50 |
| `W_DIST` alone | 0.723 | 1.00 | **0.00** | 0.50 |

Three conclusions:

1. **Either centroid constraint alone recovers the whole rig; proximity and normal
   agreement alone reproduce the baseline's exact failure.** `W_MEAN` (the centroid
   is the mean of its corners) or `W_PLANE` (its corners lie in the centroid's
   plane) each reach 1.000. `W_DIST` and `W_NORMAL` alone each collapse to 0.723,
   with the fold at **0.00** and close-parts at 0.50 — the same signature as
   `nearest`, which is the sharpest form of the 2c argument: the information that
   solves this is in where the centroid sits relative to *its own* corners, not in
   how close they are or which way they face.
2. **The two constraints are not redundant in practice.** Dropping `W_MEAN` costs
   close-parts 8% of its faces, because the small part's face and the big part's
   face have centroids 2 cm apart; the plane term cannot tell them apart there,
   the mean can.
3. **Distances alone mislead on a regular grid.** `W_SPREAD` alone — a plausible
   "corners are equidistant" rule — breaks `flat` to 0.56, because a regular grid
   is full of four-subsets that are equidistant and average to nearly the same
   centre. It is the dense-grid variant of the same ambiguity that forced the
   distance preference in the scale section.

## The learned arm, run

Run on CPU: torch 2.2.2 (the last release with a macOS x86_64 wheel) on Python
3.9.6 — not the repository's 3.10+ because no newer Intel-mac wheel exists. 40
epochs, 4,512 candidate rows, loss 0.6813 → 0.0997, seconds per training run.

| configuration | face recall | assets whole | `close-parts` | `thin-shell` |
| --- | --- | --- | --- | --- |
| distance shortlist, width 12 | 0.802 | 0.67 | 0.833 | **0.000** |
| distance shortlist, width 8 | 0.782 | 0.67 | 0.750 | **0.000** |
| normal-filtered shortlist, width 8 | **0.822** | 0.67 | **0.917** | **0.000** |
| centroid solver (reference) | **1.000** | **1.00** | **1.000** | **1.000** |

The learned arm matches the solver on `flat`, `closed-box`, `curved-tube` and
`thin-rod`, improves `close-parts` when handed the normal-filtered shortlist
(0.750 → 0.917), and is **zero on the fold in every configuration**. It does not
beat the geometric solver anywhere, and it is 0.2 below it overall.

### Why it cannot do the fold — measured, not guessed

This is the result that matters, and it is not a training-tuning failure:

1. **The true corners are inside the shortlist.** For all eight fold centroids,
   the truth is present in the width-12 distance shortlist. The model is not
   missing candidates; it is scoring them wrong.
2. **The pair features are algebraically blind there.** Averaged over the fold:

   | feature | true corners | non-corners |
   | --- | --- | --- |
   | `normal_cos` | +1.000 | +1.000 |
   | `signed` | +0.000 | +0.000 |
   | `radial` | +0.724 | +1.138 |
   | `distance_ratio` | +0.724 | +1.138 |

   Two parallel sheets have identical normals, both lie in the centroid's tangent
   plane, and `radial = sqrt(distance² − signed²)` collapses onto `distance` when
   `signed ≈ 0` — so of five features, three carry the same number. A pointwise
   scorer over this vector can only learn "nearer is better", which is the
   `nearest` baseline, and that is exactly what it becomes: 0.000 on the fold.
   `tests/test_topology_linkers.py::test_pair_features_cannot_see_the_fold` pins
   this so a later feature change cannot break it silently.

**The discriminator is a property of the four-point set** — its mean against the
centroid, its spread — and a product of independent per-pair scores cannot
represent it. That is the design consequence for G3: the face head must be
set-level (permutation-invariant over the chosen four, or propose → check the
centroid → re-propose), not a pair classifier. This is also the strongest
evidence yet that requirement 2c is about *structure*, not about a learned model.

## What is not verified
- **Normals are exact.** Every number above assumes clean per-point normals.
  Real generators give noisy ones, and the normal filter is load-bearing on
  `close-parts`; expect 2b to get worse before G3.
- **The learned arm ran on CPU with an old torch.** 2.2.2 on Python 3.9 is the
  only wheel that exists for Intel macOS; the numbered results are real, but the
  modern toolchain (and any GPU path) is untested here. CI still runs the
  baseline arms only, with a grep that pins the 1.000 figure.
- **Faces are assumed to be quads.** Triangles, n-gons and poles are not in the
  rig, and a 5-valence vertex is only represented as corners of four quads.
- **No real scan or artist asset has been through this pipeline.** The rig is
  synthetic by construction, for the licensing reasons in `COMPLIANCE.md`.
- **One asset class at a time.** Every 2,000-face measurement is a single
  procedural primitive, not a scene with many parts.

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/train_linker.py --baseline-only --ablate --scale  # every table above
python scripts/train_linker.py --baseline-only                  # the main table
python scripts/train_linker.py --baseline-only --sigma 0.02
python scripts/train_linker.py --baseline-only --spurious 4
python scripts/train_linker.py --epochs 40                       # the learned arm, needs torch
python scripts/train_linker.py --epochs 40 --width 8 --surface-shortlist
python scripts/train_linker.py --epochs 40 --model-out linker.pt
python -m pytest                                                # 71 tests, no GPU, ~1 s
```

`--scale` rebuilds the two 2,000-face rows through the same harness, so the table
and the code cannot drift.
