# G2 — the decoder experiment

![Face recall by failure mode](figures/g2-categories.svg)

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
2,000-face tier and the learned arm. Every number below comes from
`scripts/train_linker.py` in this repository — the geometric tables from
`--baseline-only --ablate --scale`, the learned ones from the GPU commands at the
end — on a held-out corpus (train seed 0, evaluate seed 1 unless stated): 48
assets of 4–32 faces, whose parameters are sampled so no two are copies. Nothing
here is transcribed from a notebook.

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

Cells are `face recall · assets whole · acceptance`. Assets vary: every generator
samples its parameters, so these 48 are 48 different meshes.

| condition | four nearest points | centroid solver |
| --- | --- | --- |
| clean | 0.618 · 0.67 · 0.93 | **1.000 · 1.00 · 1.00** |
| noise σ=0.005 | 0.555 · 0.50 · 0.87 | **0.998 · 0.98 · 1.00** |
| noise σ=0.02 | 0.429 · 0.33 · 0.86 | **0.876 · 0.71 · 0.99** |
| 4 decoy points | 0.359 · 0.00 · 0.89 | **0.975 · 0.83 · 0.99** |
| σ=0.01 + 4 decoys | 0.323 · 0.00 · 0.87 | **0.746 · 0.04 · 0.99** |

Per category, clean, solver: 1.000 recall and 1.00 exact in all six.
Per category, clean, nearest: 1.000 in `flat`, `closed-box`, `curved-tube` and
`thin-rod`; **0.000 in `thin-shell`** and **0.333 in `close-parts`** — the two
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
| 2b. perturbed anchors | thin-shell ≥ 90% while the mean stays high | 0.993 at σ = 0.005; 0.632 at σ = 0.02 | **pass at σ ≤ 0.005, fail at σ = 0.02** |
| 2c. anchor ablation | centroid coordinates must earn their keep | proximity alone: 0.000 on the fold, 0.55 on close parts; the centroid's mean or plane alone: 1.000 | **pass** |
| 2a′. 2,000 faces | the roadmap's exit scale | 1.000 on a 2,025-face grid and a 1,922-face double sheet | **pass** |

2b's honest reading: the shells now vary from 0.5% to 2% of a cell apart, so at
σ = 0.02 a sheet can be closer than the noise and the fold collapses to 0.632.
Decoys and noise together are the other open defect — 0.746 recall, 4% of assets
whole — because a jittered duplicate beats the true corner into the eight-candidate
shortlist. Both are recorded as failures, not rounded away.

### Ablations (clean, solver)

| removed term | face recall | assets whole | `flat` | `thin-shell` | `close-parts` |
| --- | --- | --- | --- | --- | --- |
| none (full) | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |
| `W_MEAN` (centroid = mean of corners) | 0.986 | 0.83 | 1.00 | 1.00 | **0.92** |
| `W_SPREAD` (equidistant corners) | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |
| `W_NORMAL` (normal agreement) | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |
| `W_PLANE` (out-of-plane offset) | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |
| `W_DIST` (prefer nearer corners) | 0.995 | 0.96 | **0.97** | 1.00 | 1.00 |
| normal filter on the shortlist → distance-only | 0.980 | 0.83 | 1.00 | 1.00 | 0.92, 0 whole |

And the single-term runs, which are the interesting ones:

| only this term | face recall | `flat` | `thin-shell` | `close-parts` |
| --- | --- | --- | --- | --- |
| `W_MEAN` alone | **1.000** | 1.00 | 1.00 | 1.00 |
| `W_PLANE` alone | **1.000** | 1.00 | 1.00 | 1.00 |
| `W_SPREAD` alone | 0.940 | 0.70 | 1.00 | 0.92 |
| `W_NORMAL` alone | 0.655 | 1.00 | **0.00** | 0.55 |
| `W_DIST` alone | 0.655 | 1.00 | **0.00** | 0.55 |

Three conclusions:

1. **Either centroid constraint alone recovers the whole rig; proximity and normal
   agreement alone reproduce the baseline's exact failure.** `W_MEAN` or `W_PLANE`
   each reach 1.000. `W_DIST` and `W_NORMAL` alone each collapse to 0.655, with the
   fold at **0.00** and close-parts at 0.55 — the same signature as `nearest`,
   which is the sharpest form of the 2c argument: the information that solves this
   is in where the centroid sits relative to *its own* corners, not in how close
   they are or which way they face.
2. **The two constraints are not redundant in practice.** Dropping `W_MEAN` costs
   close-parts 8% of its faces, because the small part's face and the big part's
   face have centroids 1–4 cm apart; the plane term cannot tell them apart there,
   the mean can.
3. **The distance term exists for dense grids.** Dropping it costs `flat` 3% here
   and 5% at 2,025 faces (see the scale section), because a regular grid is full of
   four-subsets that average to nearly the same centre.

## The learned arm, run — and a conclusion I had to withdraw

### First, the corpus leaked

The first learned arm to beat expectation did it for the wrong reason. With
fixed-parameter generators, 192 "assets" were 32 copies of the same six meshes;
192 assets and 200 epochs scored **1.000 on the held-out seed**, which is the
sound of memorisation, not of a method. Every generator now samples size, aspect
and subdivision from the rng (commit `d1c960d`), so 192 assets are 192 different
meshes. Every number below is on that varied corpus.

### Results

Trained on one seed, evaluated on another, 192 assets each (two seed pairs in the
last row). Runs on CPU and on an RTX 4090 give identical numbers, so nothing here
is a toolchain artefact.

| configuration | face recall | assets whole | `close-parts` | `thin-shell` |
| --- | --- | --- | --- | --- |
| 48 assets, 40 epochs, distance w12 | 0.903 | 0.75 | — | **0.697** |
| 192 assets, 200 epochs, distance w12 | 0.980 | 0.98 | 1.000 | 0.916 |
| 192 assets, 200 epochs, surface w8 | **0.996** | 0.99 | 1.000 | **0.985** |
| same, seeds 2→3 / 4→5 | 0.996 / 1.000 | 0.99 / 1.00 | 1.000 | 0.984 / 1.000 |
| centroid solver (reference) | **1.000** | **1.00** | **1.000** | **1.000** |

### What this overturns

On the first, small corpus the learned arm scored **0.000 on the fold**, and I
wrote here that the five pair features were algebraically blind to it and that
the G3 face head would therefore have to be set-level. **That was wrong.** With
three times the data and five times the epochs the same 4,609-parameter model
learns the fold at 0.985: the margin is real, just narrow — a corner on the other
sheet is 0.5–2% of a cell off this centroid's plane, and 48 assets at 40 epochs
is not enough to find a margin that thin.

What survives:

1. **Proximity alone still fails outright** on the fold (0.000) and on close
   parts (0.250) — that is the 2c evidence and it is unchanged.
2. **A learned pair scorer can carry the fold** once it has data. A set-level head
   is no longer *required* by this rig; it would have to earn its place by beating
   the solver or by transferring to real data, and neither is shown.
3. **The solver still needs no training at all** and still scores 1.000. On this
   rig the learned head buys nothing the geometry does not already give. The
   interesting comparison — learned versus geometric on *real* scans — is G3 work
   and has not been done.
4. **The rig is six families.** Training and evaluation both draw from the same
   six procedural shapes, so 0.996 measures capacity on that family set, not
   transfer. A model can learn "two parallel sheets" as a shape rather than as a
   principle. This is the largest remaining caveat in the whole experiment.

### What the tests pin

`test_fold_margin_is_narrow_but_real` asserts that the other sheet's offset is
larger than this sheet's and smaller than 5% of a cell edge — the measurement
behind "narrow but real". `test_proximity_alone_still_fails_on_a_thin_shell`
keeps the baseline honest, and `test_solver_recovers_a_dense_grid` keeps the
2,000-face ambiguity from coming back.

## What is not verified

- **The rig is six families.** Training and evaluation both draw from the same six
  procedural shapes, so 0.996 measures capacity on that family set, not transfer.
  A model can learn "two parallel sheets" as a shape rather than as a principle.
  This is the largest caveat in the experiment.
- **Normals are exact.** Every number assumes clean per-point normals. Real
  generators give noisy ones, and the normal filter is load-bearing on
  `close-parts`; expect 2b to get worse before G3.
- **Faces are assumed to be quads.** Triangles, n-gons and poles are not in the
  rig, and a 5-valence vertex is only represented as corners of four quads.
- **No real scan or artist asset has been through this pipeline.** The rig is
  synthetic by construction, for the licensing reasons in `COMPLIANCE.md`.
- **One asset class at a time.** Every 2,000-face measurement is a single
  procedural primitive, not a scene with many parts.
- **The learned arm has run on two toolchains only.** torch 2.6.0+cu124 on an
  RTX 4090 (Linux) and torch 2.2.2 on CPU (macOS x86_64) give identical numbers.
  The CI still runs the baseline arms only, with a grep that pins the 1.000 figure.

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/train_linker.py --baseline-only --ablate --scale  # every table above
python scripts/train_linker.py --baseline-only                  # the main table
python scripts/train_linker.py --baseline-only --sigma 0.02
python scripts/train_linker.py --baseline-only --spurious 4
python scripts/train_linker.py --epochs 40                       # the learned arm, needs torch
python scripts/train_linker.py --per-category 32 --epochs 200 --device cuda \
    --width 8 --surface-shortlist                               # the 0.996 row, on a GPU
python scripts/train_linker.py --per-category 32 --epochs 200 --device cuda \
    --width 8 --surface-shortlist --train-seed 4 --test-seed 5
python -m pytest                                                # 71 tests, no GPU, ~1 s
```

`--scale` rebuilds the two 2,000-face rows through the same harness, so the table
and the code cannot drift.
