# OpenQuads

OpenQuads measures quad meshes the way a studio would, and publishes what the
commercial image-to-3D APIs leave out: how much an artist still has to fix. It is
the open path to the quad half of those pipelines — given points, it rebuilds the
connectivity — and every number on this page is reproducible from this repository.

<a href="docs/BENCHMARK.md"><img src="https://img.shields.io/badge/Read%20the%20scorecard-0969da?style=for-the-badge" alt="Scorecard"></a>
<a href="docs/G2-DECODER.md"><img src="https://img.shields.io/badge/Decoder%20experiment-1a7f37?style=for-the-badge" alt="Decoder experiment"></a>
<a href="docs/SQUADGEN-BASELINE.md"><img src="https://img.shields.io/badge/Baseline%3A%20SQuadGen-8250df?style=for-the-badge" alt="Baseline"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-555?style=for-the-badge" alt="License"></a>

![Connectivity from points: what the decoder receives, what proximity does with it, what the centroid constraint does with it](docs/figures/results-grid.svg)

**Orbit it yourself →** [a real artist mesh, ten chosen cases and twelve held-out assets, one camera, both arms](https://wangsheng1991.github.io/openquads/viewer.html)
— it opens on a 2,144-quad duck (0.873 nearest, 1.000 solver), then the four families
where proximity already wins and stays in the list, the fold at
200 and at 1,922 faces (it recovers **nothing** either time, while the centroid
solver recovers everything), a noise ladder where the solver goes 0.96 → 0.54 → 0.07,
and an unselected dozen from the test corpus that lands on the same numbers. Nothing
is loaded from a network, so `docs/viewer.html` works opened straight from disk.

## Highlights

- **Recovers connectivity from points alone.** Throw away a quad mesh's faces and
  hand back one point per corner plus one per face centroid: **1.000 face recall**
  on the stress rig, **0.950** on a 13,764-quad artist layout. No model, no GPU —
  a geometric objective, ~3 s per 2,000 faces on one core.
- **Measures what the vendors don't.** Four pillars — topology, geometry,
  editability, texture — scored per asset, with the losses left in the table. The
  composite is never published without its pillars beside it. That includes the
  files themselves: [the arena baseline](docs/ARENA-BASELINE.md) reads 30 public
  downloads, and the same three prompts come back as **11,028 to 2,762,652
  triangles**, with up to 2,952 non-manifold edges in one model's three files. The
  same page censuses all **2,313** GLBs in that corpus from their headers alone:
  **17 of them are under 1% thick, 16 of those a 0.002-deep sheet from one model** —
  4.7 million triangles of owl, avocado and pharaoh, all cut to the same depth. Not
  every download is an object.
- **Supplies the quad layer a download lacks.** Every image-to-3D output is
  triangles, and [pairing](docs/QUAD-LAYER.md) turns them back: **76–79% of the faces
  in a real arena download come out quads**, 92.6% on a triangulated artist layout, for
  0.16–0.29% of the surface. It is not generation — the same page shows why the decoder
  cannot invent a layout from sampled centres (0.046 recall, 353 shells).
- **Zero runtime dependencies.** Stdlib only, `pip install -e .`, the whole suite
  runs in about a second, CI on Python 3.10–3.13. The report generator, the figures and the
  renderer are all in this repository.
- **Ships its failures.** Two of twelve baseline runs crashed and are in the
  [baseline report](docs/SQUADGEN-BASELINE.md); two published claims were withdrawn
  after measurement and are in the [decoder log](docs/G2-DECODER.md). A benchmark
  that only prints its wins is worth nothing.
- **Every figure regenerates** with `python scripts/make_figures.py`, and the
  interactive viewer with `python scripts/make_viewer.py` — no third-party asset is
  shipped to make a picture, which is what
  [docs/COMPLIANCE.md](docs/COMPLIANCE.md) §4 requires.

The claim this project aims at, and refuses to make before the evidence exists:

> At the same face budget, a quad mesh produced by this project needs *less
> artist repair time* than the mesh a commercial image-to-3D API returns.

The name is the positioning, in the `OpenSora` / `OpenLLaMA` sense: quad meshes
are the feature commercial APIs charge for, so here is the open path to them —
from image to editable asset, with the numbers attached.

![The image-to-3D chain, with the quad-layout link this project owns](docs/figures/pipeline.svg)

Nothing left of the accent box is ours; we call those projects and measure their
output. The box itself — connectivity from points — is what G2 built and what
`docs/G2-DECODER.md` measures.

### Where it stands

| | commercial image-to-3D (e.g. Tripo P2.0) | OpenQuads today |
| --- | --- | --- |
| native quad output | yes, up to 25,000 quads | **not yet** — decoder gate G2 passed from *given* anchors, generator not wired |
| face decoder | 25,000-quad output, vendored | 1.000 face recall from given anchors, learned head 0.996 — a tie, not a win |
| face-budget conditioning | yes | planned (G3) |
| editable master file | vendor-dependent export | OBJ master + GLB preview, by design |
| published repair-time benchmark | no | **yes** — this repository |
| licence | closed, per-credit | Apache-2.0 |
| cost per asset | per generation | your electricity |

Two of those rows are honest gaps, and the README will keep saying so until they
are not.

```
status   v0.2 · measurement layer complete · decoder gate G2 passed · generation pipeline not wired yet
license  Apache-2.0
python   3.10+
deps     none at runtime (stdlib only)
```

---

## Why this exists

Commercial image-to-3D moved from "pretty triangle soup" to "production quads"
in 2026. Tripo's P2.0 generates native quad meshes up to 25,000 faces, with part
separation and region-level re-editing; VAST's chief scientist describes the
P-series as diffusion over a continuous encoding of discrete connectivity
(Nexus, arXiv 2607.13563). The open stack has every ingredient except the
comparison: TRELLIS.2 gives textured geometry, SQuadGen gives quad layouts,
SUPRA-Tex textures an arbitrary mesh — but nothing publishes an honest,
same-face-count measurement of the thing studios actually pay for, which is
*how much work is left for a human*.

OpenQuads is two things in one repository:

1. **The scorecard** — deterministic, dependency-free measurements of a quad
   asset's topology, geometry, editability and texture usage, plus a harness that
   scores our output against a commercial baseline side by side.
2. **The research bet** — a model that, given a shape and a face budget, emits
   quad topology directly. Its first gate is not scale, it is arithmetic: can a
   learned face decoder beat the classical baselines on edit probes at 2,000
   faces? See [docs/ROADMAP.md](docs/ROADMAP.md).

## What works today

```bash
pip install -e .                       # no runtime dependencies
openquads samples ./samples            # synthetic fixtures used by the tests
openquads score samples/quad-grid.obj
openquads compare bench/manifest.example.json --md report.md
python scripts/train_linker.py --baseline-only   # the G2 decoder experiment, no GPU
python scripts/make_figures.py         # every figure in this repository
```

Every figure under `docs/figures/` is generated by `scripts/make_figures.py` from
this repository's own synthetic corpus, rendered to SVG by a small stdlib
projector — no third-party asset is shipped to make a picture, which is what
[docs/COMPLIANCE.md](docs/COMPLIANCE.md) §4 requires.

```
samples/quad-grid.obj
  25 vertices · 16 faces · 40 edges · 1 shell (0 closed) · boundary edges 16 · non-manifold edges 0
  topology      100.0    quads 16/16
  geometry      100.0    non-planar quads 0.0%
  editability    50.0    closed strips 0/8
  texture       100.0    atlas coverage 100.0%
  composite      87.5
```

`openquads compare` reads a manifest that pairs our exported mesh with a
baseline mesh for each asset and writes a per-asset table plus the aggregate.
The row below is the **layout of a report, not a measurement** — real rows need
baseline exports on the same corpus:

| asset | faces | quads | topology | geometry | editability | texture | composite | Δ composite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *(illustrative)* camera-01 | 1998 | 1998 / 1998 | 100.0 / 96.2 | 99.1 / 88.4 | 74.3 / 61.0 | 81.2 / 79.9 | 89.4 / 82.6 | +6.8 |

### The decoder experiment, measured

![A folded thin shell decoded four ways: truth, anchors, proximity, solver](docs/figures/g2-thin-shell.svg)

One picture carries the whole argument: the anchors are correct in both right-hand
panels, and only the objective decides whether the decoder rebuilds two sheets or
shreds them. Everything below is that experiment at scale.



G2 asks whether quad connectivity can be recovered from *correct* anchors (one
point per vertex, one per face centroid, plus a face budget) — the fork every
downstream stage depends on. Six procedural failure modes, 48 held-out assets,
exact face-set matching:

| condition | four nearest points | centroid solver |
| --- | --- | --- |
| clean anchors | 0.618 recall · 67% of assets whole | **1.000 · 100%** |
| 2% positional noise | 0.429 · 33% | **0.876 · 71%** |
| 4 decoy points | 0.359 · 0% | **0.975 · 83%** |
| noise + decoys | 0.323 · 0% | 0.746 · 4% *(the open failure)* |
| two sheets, 1,922 faces | 0.000 · 0% | **1.000 · 100%** |

Proximity is perfect on flat, boxed, tubular and rod-like assets and **zero on a
folded thin shell** — which is the entire argument for centroid conditioning. At
2,000 faces the solver recovers both the dense grid and the fold whole, on one CPU
core in about three seconds per asset.

A 4,609-parameter learned head over pair features reaches 0.996 on 3× the assets
and 5× the epochs (RTX 4090) — level with the solver, not ahead of it. Two claims
in this document were withdrawn after measurement rather than kept: a corpus of
repeated meshes let the learned head "win" at 1.000, and a conclusion about which
features are learnable turned out to be a statement about undertraining. Both are
written up, because a benchmark that only publishes the results that survived is
worth nothing: [docs/G2-DECODER.md](docs/G2-DECODER.md).

The harness never calls a vendor API itself — you export the baseline once, under
whatever licence you have, and the comparison is reproducible from files. Why
that separation is not optional: [docs/COMPLIANCE.md](docs/COMPLIANCE.md).

## What is measured

| pillar | question it answers | inputs |
| --- | --- | --- |
| **topology** | can a pipeline consume this — all quads, consistent winding, no non-manifold edges | quad ratio, winding consistency, non-manifold pressure |
| **geometry** | do the quads shade — flat enough, no degenerate faces | non-planar quad ratio, degenerate ratio |
| **editability** | can an artist grab a ring and pull it | closed-strip ratio, strip coverage, valence regularity |
| **texture** | did the atlas earn its budget | UV coverage, texel-density spread, out-of-range UVs |

Definitions, thresholds and formulas: [docs/BENCHMARK.md](docs/BENCHMARK.md).
The composite is a benchmark convention, not a physical measurement — any report
that quotes it must quote the pillars beside it, and must run the human edit
probe before claiming a production win.

## What this project does not have yet

Being explicit, because a benchmark project that hides its gaps is worthless:

- **No generation pipeline in this repository.** The image → geometry → quad
  layout → texture chain is specified in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
  and runs on upstream projects that need a CUDA GPU; nothing here fakes it.
- **No trained model that beats geometry.** The learned head reaches 0.996 against
  the solver's 1.000 on 192 varied assets, and both are trained and tested on the
  same six procedural families — so it measures capacity, not transfer. Real scans
  are G3 work; the numbers are in [docs/G2-DECODER.md](docs/G2-DECODER.md).
- **No published comparison numbers against a commercial API.** The table above is
  the *shape* of a report; those rows need baseline exports under a licence that
  allows it. What does exist is a measured open baseline: SQuadGen run end to end on
  six meshes with two seeds each, scored by this card, with the two layouts where its
  extractor crashed left in the table — [docs/SQUADGEN-BASELINE.md](docs/SQUADGEN-BASELINE.md).

## Prior art and credits

OpenQuads builds on, and takes its measurement cues from:

- **TRELLIS.2** (Microsoft, MIT) — image-to-3D geometry with PBR output.
- **SQuadGen** (MSRA + Tsinghua, SIGGRAPH 2026, MIT) — quad layout synthesis, and
  the source of the loop-simplicity idea.
- **SUPRA-Tex** (Huawei, MIT) — PBR texturing of an existing mesh.
- **QuadLink** (arXiv 2605.16813) — centring faces on predicted centroids before
  linking vertices; the design our decoder experiment starts from.
- **Nexus** (arXiv 2607.13563) — vertices as octree-organised sparse voxels, and
  topology as a continuous per-vertex field.
- **CraftsMan** — the reminder that artist-style topology is a learnable prior.

This project is independent. It is not affiliated with, endorsed by, or derived
from VAST/Tripo, and it does not redistribute any vendor output.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
