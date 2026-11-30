# QuadSmith

**An open, measurable path from one image to an editable quad-mesh asset.**

QuadSmith is a research project with a published scorecard. It aims at one
specific claim, and it refuses to make any other:

> At the same face budget, a quad mesh produced by this project needs *less
> artist repair time* than the mesh a commercial image-to-3D API returns.

Everything here exists to test that claim in public — starting with the part
nobody in the open-source 3D ecosystem publishes: **how you measure it.**

```
status   v0.1 · measurement layer complete · generation pipeline not wired yet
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

QuadSmith is two things in one repository:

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
quadsmith samples ./samples            # synthetic fixtures used by the tests
quadsmith score samples/quad-grid.obj
quadsmith compare bench/manifest.example.json --md report.md
```

```
samples/quad-grid.obj
  25 vertices · 16 faces · 40 edges · 1 shell (0 closed) · boundary edges 16 · non-manifold edges 0
  topology      100.0    quads 16/16
  geometry      100.0    non-planar quads 0.0%
  editability    50.0    closed strips 0/8
  texture       100.0    atlas coverage 100.0%
  composite      87.5
```

`quadsmith compare` reads a manifest that pairs our exported mesh with a
baseline mesh for each asset and writes a per-asset table plus the aggregate.
The row below is the **layout of a report, not a measurement** — real rows need
baseline exports on the same corpus:

| asset | faces | quads | topology | geometry | editability | texture | composite | Δ composite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *(illustrative)* camera-01 | 1998 | 1998 / 1998 | 100.0 / 96.2 | 99.1 / 88.4 | 74.3 / 61.0 | 81.2 / 79.9 | 89.4 / 82.6 | +6.8 |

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
- **No trained model.** The face decoder is the first experiment, gated in
  [docs/ROADMAP.md](docs/ROADMAP.md).
- **No published comparison numbers.** The table above is the *shape* of a
  report; real rows require baseline exports on the same corpus.

## Prior art and credits

QuadSmith builds on, and takes its measurement cues from:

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
