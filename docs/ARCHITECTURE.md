# Architecture

Two halves: a **pipeline** that must eventually produce an asset, and a
**measurement layer** that decides whether the asset is any good. v0.1 ships the
second half, because every later decision depends on being able to see it.

```
image
  │
  ▼
[TRELLIS.2]            geometry + PBR, triangle output          (upstream, CUDA)
  │  mesh.obj / .glb
  ▼
[topology stage]       OUR RESEARCH: shape + face budget → quad topology
  │  quad mesh, no UVs
  ▼
[atlas + SUPRA-Tex]    unwrap, then re-texture the existing mesh  (upstream, CUDA)
  │
  ▼
quad asset  →  asset.obj (editable master) + asset.glb (preview)
  │
  ▼
[quadsmith score]      the scorecard this repository ships
```

**Why texturing happens *after* topology.** Retopology destroys the UV atlas the
geometry stage produced: face count, connectivity and seams all change, so no UV
from TRELLIS.2 survives. SUPRA-Tex can texture an existing mesh with a matching
camera, which is exactly the contract needed here. Re-using the original atlas is
not an option, and shipping the triangle version's texture would produce the
classic failure mode — a turntable that looks finished and a downloaded file that
is unusable in a DCC tool.

## Module map (this repository)

| module | responsibility | notes |
| --- | --- | --- |
| `quadsmith.mesh` | `Mesh` model, OBJ + ASCII PLY readers, exact round-trip writer | stdlib only; no numpy, no trimesh |
| `quadsmith.metrics` | topology / geometry measurement | every count is derived from an explicit edge map |
| `quadsmith.loops` | quad strip (edge-loop band) extraction | orbit of `(face, axis)` states |
| `quadsmith.uv` | atlas coverage and texel-density spread | 64×64 probe, documented constant |
| `quadsmith.score` | pillars + composite | formulas live in docs/BENCHMARK.md and in one function |
| `quadsmith.compare` | manifest-driven side-by-side scoring | never calls a vendor API |
| `quadsmith.cli` | `score` / `compare` / `samples` | the whole surface, no hidden commands |

Runtime dependencies: none. A reviewer can read the path from file bytes to
scorecard without trusting a black box, and CI runs on a stock Python image.

## The topology stage

This is the part that does not exist yet, and its contract is deliberately small
so it can be validated before it is expensive.

```python
# contract, not code
def generate_topology(
    surface_points: list[tuple[float, float, float]],   # sampled from the input mesh
    face_budget: int,                                  # 500 … 25_000
) -> Mesh:                                             # quads, no UVs
    ...
```

Design choices, and the reasoning that has to beat its alternative:

**Vertices *and* face centroids.** The decoder predicts two sets of anchors: the
low-poly vertices and one centroid per intended face. Linking is then
centroid-conditioned — "which four vertices belong to *this* patch of surface" —
instead of "which four points are closest in space". On thin shells, folded
cloth and nearby parts, the four nearest points to a location routinely belong to
two different surfaces; a centroid carries the surface identity that proximity
does not. QuadLink (arXiv 2605.16813) makes exactly this move and reports the
contrastive training that makes it work; our first experiment is whether that
representation survives our own data.

**Quad-first, triangle-tolerant.** Output is quad-dominant: a stray triangle is
cheaper than an n-gon that no tool can select. Assembly validates each candidate
face — no repeated vertex, no crossing edges, no edge already claiming two faces
— and emits the quad when four corners close, else the best triangle.

**Diffusion over serialisation.** Autoregressive token meshes accumulate error
along the sequence and grow expensive with face count. Nexus (arXiv 2607.13563)
shows the alternative: vertices as octree-organised sparse voxels generated
coarse-to-fine, then topology as a continuous per-vertex field. Face-count
conditioning lives in the first stage, so one model serves every budget.

**Face budget as a condition, not a post-process.** Decimating a 25k mesh down to
2k destroys exactly the edge flow the project is graded on. The budget is an
input to generation.

## Data

| source | what it gives | licence position |
| --- | --- | --- |
| SQuadGen's released quad-layout dataset | ~230k curated quad layouts | MIT repository; dataset terms to be confirmed per file before use |
| own procedural + commissioned assets | ground truth with clean flow | ours |
| CC0 / CC-BY libraries | variety, attribution required | per-asset licences recorded in the corpus manifest |
| vendor API outputs | comparison only | **never training** — see [COMPLIANCE.md](COMPLIANCE.md) |

The Tri-to-Quad operator from QuadLink is the fallback for turning artist triangle
meshes into quad-dominant training pairs; it is a data-production milestone in its
own right, not a utility function.

## Interfaces to the upstream stages

They are external programs. This repository does not vendor them, does not wrap
their weights, and does not pretend to run them without a GPU:

```bash
# geometry
python -m trellis2.generate --image ref.png --out geometry.obj
# layout (Mode A baseline, and the v0 pipeline's topology stage)
python -m squadgen.infer --input geometry.obj --out layout.obj
# texture
python -m supratex.texture --mesh layout.obj --image ref.png --out textured.glb
# measure
quadsmith score layout.obj --json layout.json
```

A run is only "done" when `quadsmith compare` produces a row for it.
