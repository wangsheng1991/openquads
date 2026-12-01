# What an arena download actually is

The [3D Arena](https://huggingface.co/spaces/3d-arena/3d-arena) is a blind pairwise
leaderboard for image-to-3D, and its corpus ([`3d-arena/3d-arena`](https://huggingface.co/datasets/3d-arena/3d-arena),
MIT) holds one rendered answer per prompt per model — 27 models, 2,717 outputs. It
is the only public corpus of current image-to-3D output that does not require
generating anything ourselves, so it is the right place to check the claim this
repository makes in prose: *the vendor mesh is not the asset an artist wants*. So
far that sentence had no numbers attached to it. Here are some.

This is not a leaderboard re-run. Elo already exists. This is a measurement of the
**files**: how many faces arrive, whether they are watertight, and what is missing.

## Method

- 10 models, 3 prompts each, taken **by position in the prompt list**, not by looking
  at the output: `A_cartoon_house_with_red_roof`, `a_fox`, `a_red_sports_car_on_the_road`.
- Each file is downloaded, read with `openquads.gltf`, measured, and **deleted**. No
  arena asset is kept, committed or shipped — `docs/COMPLIANCE.md` §4.
- Triangles are read straight from the glTF accessors. Topology needs welding and an
  edge map, so it runs only on files under 400,000 triangles; above that the cell is
  `—`, not an estimate. Welding is at 1e-6 in the file's own units: a coarser weld
  merges shells that merely touch, and the shell count moves with it.

    python scripts/arena_baseline.py --prompts 3 --out /tmp/arena.md

- A second, cheaper pass covers the whole corpus: `scripts/arena_flatness.py` reads each
  GLB's JSON chunk with a ranged HTTP request — 32 KB, not the file — and reports the
  bounding box the exporter declared. No geometry is built and nothing is stored.

    python scripts/arena_flatness.py --jsonl /tmp/flat.jsonl --out /tmp/flat.json

## The same prompt, three models

*A photograph of a portrait of a statue of a pharaoh wearing steampunk glasses* —
one prompt, three downloads, rendered from the files themselves at native density.
No retouching, no decimation, no picking the good angle: each sits in the same
camera, framed on its own bounding sphere.

| TRELLIS · 33,460 triangles | Hunyuan3D-2.1 · 40,000 triangles | Meshy-6 · 299,306 triangles |
| --- | --- | --- |
| ![TRELLIS](figures/arena-trellis.png) | ![Hunyuan3D-2.1](figures/arena-hunyuan3d-21.png) | ![Meshy-6](figures/arena-meshy-6.png) |

This is what "it works" looks like in 2026, and it is the reason the rest of this
repository is not a leaderboard. All three are recognisable; two are a head and
shoulders with the glasses modelled; the third spends nine times the triangles of
the first to say the same thing. None of them is a quad mesh, none of them has a
face budget you chose, and the thing an artist would do next — retopologise — is
identical in all three cases.

The images are renders of MIT-licensed arena assets, produced at bake time from
files that are downloaded and deleted; the meshes themselves are not in this
repository. `python scripts/arena_render.py` regenerates all three.

## Measured (2026-12-01)

![Ten models, the same three prompts: triangle budgets from 12,664 to 1,882,532](figures/arena-budget.svg)

| model | files | triangles, median (min–max) | boundary edges | non-manifold | shells |
| --- | --- | --- | --- | --- | --- |
| Meshy-5 | 3 | 87,808 (69,844–93,980) | 0 | 0 | 3 |
| Meshy-6 | 3 | 298,829 (296,021–299,720) | 142 | 189 | 8 |
| Meshy-7 | 3 | 1,882,532 (1,292,154–1,941,932) | — | — | — |
| Hunyuan3D-2 | 3 | 40,000 (40,000–40,000) | 0 | 0 | 3 |
| Hunyuan3D-2.1 | 3 | 40,000 (40,000–40,000) | 0 | 0 | 9 |
| TRELLIS | 3 | 12,664 (11,028–40,738) | 23 | 26 | 14 |
| TRELLIS.2-4B | 3 | 283,855 (280,490–289,032) | 339 | 2,952 | 156 |
| TripoSG | 3 | 1,782,080 (1,525,648–2,762,652) | — | — | — |
| InstantMesh | 3 | 70,032 (56,932–151,556) | 0 | 0 | 82 |
| Hi3DGen | 3 | 832,220 (470,364–1,313,828) | — | — | — |

Across the 21 files small enough to measure: **504 boundary edges, 3,167 non-manifold
edges, 2,582,529 triangles**.

## Four things the table says

1. **The face budget is the model's, not yours.** The same three prompts come back as
   11,028 triangles from TRELLIS and 2,762,652 from TripoSG — a **250× spread**, with
   nothing in the request that asked for either.
2. **Two models answer every prompt with exactly 40,000 triangles.** Hunyuan3D-2 and
   2.1 return the same count on all three prompts, to the triangle: both are
   decimating to a fixed budget before export. A clean number, and an invisible one —
   you cannot ask for 8,000.
3. **Some of it does not arrive editable.** TRELLIS.2-4B's three files carry 2,952
   non-manifold edges and 156 shells; Meshy-6 carries 189 non-manifold edges; InstantMesh
   returns **82 disconnected shells** for three objects that are each one piece to the
   eye. A shell count is not an aesthetic; it is how many pieces a modifier, a UV unwrap
   and a bake have to be run on.
4. **Nothing here is a quad.** glTF cannot represent a quad face — every file is
   triangles, and a model that generates an internal quad layout still ships triangle
   pairs. That is the gap this project is about, and it is a gap in the *format*, not
   only in the models: the quad half of the pipeline has to be rebuilt by whoever wants
   it, and today that is an artist.

## Not every download is an object

One file in the corpus is not an object at all, and it is worth starting there.
TRELLIS.2-4B's answer to *a photograph of a portrait of a statue of a pharaoh wearing
steampunk glasses* carries **297,746 triangles inside 1.0015 × 1.0015 × 0.002** — a
sheet two thousandths as thick as it is wide. Two independent readings agree: the
accessor bounds declared in the file's own header, and `openquads.gltf` rebuilding all
297,746 triangles with the node transforms applied. It is the file, not the reader.

One prompt is a sample of one, so here is the census: **every GLB in the corpus, 2,313
files across 23 models**, each read from the JSON chunk at the head of the file with a
ranged HTTP request — about 32 KB per file instead of a 300 MB download, no geometry
built, nothing written to disk, nothing kept.

![Every download by thinness](figures/arena-flatness.svg)

Thinness is the smallest bounding-box extent over the largest. A solid object sits near
0.5: 2,296 of 2,313 files are above 1%, the median is **0.558**, and the bulk is between
0.25 and 1. Seventeen files are under 1%:

| files | model | thinness | triangles | what it is |
| --- | --- | --- | --- | --- |
| 16 | TRELLIS.2-4B | 0.001972–0.002664 | 4,704,698 total, median 296,915 | **a 1.0015-wide sheet, 0.002 deep**, for a barred owl, an owl on a wire, an ice-cream cone, a plant, a giraffe, an avocado, a baby penguin in a blue hat, a handpalm, a pharaoh |
| 1 | Hunyuan3D-2.1 | 0.0091 | 40,000 | *a bloody mary cocktail* |

Opened one by one, the sixteen are consistent rather than coincidental: twelve are exactly
**1.0015 × 1.0015 × 0.002**, three are 0.69 or 0.94 tall at that same width and depth, and
one is 1.0007 × 1.0008 × 0.0027. Different subjects, different heights, and one depth —
**0.002**, in fifteen of the sixteen, to six decimals. The next thinnest TRELLIS.2-4B file
is 0.0164, so this is not a tail of genuinely flat objects: it is a cluster with a gap on
both sides of it, and the cluster is one model.

Two things follow.

1. **A fixed sheet is not a geometry failure; it is a mode of the pipeline.** 16 of this
   model's 101 answers were made the same way: the triangles, all ~297,000 of them, went
   into a plane 0.002 deep, whatever the subject. Whatever produced that — the
   exporter, a texture-to-mesh path, a canonical-thumbnail branch — the file that
   arrives is a canvas, and the questions this repository asks about topology, shells
   and quad layout do not apply to it at all.
2. **The leaderboard cannot see this, and is not supposed to.** Elo measures which
   render a stranger preferred. A sheet renders; at one viewing angle, from the front,
   plausibly. The mismatch is not a scoring error in the arena — it is the gap between
   *looks right* and *is a mesh*, and it is the gap this repository measures.

Re-run it yourself — the corpus is MIT, the reads are ranged, nothing is stored:

    python scripts/arena_flatness.py --jsonl /tmp/flat.jsonl --out /tmp/flat.json

What thinness cannot tell you: a poster, a relief and a broken export are the same
number, and a thin part of a large object never moves the file's bounding box. The
census says these files are two-dimensional; it does not say whether the model, the
exporter or the corpus's conversion produced them, and from here that cannot be
separated. It is also a measurement of the *file*, never of the vendor's best output.

## What this does not say

- It is not a quality judgement. Elo measures which result people preferred; this
  measures the file they would have to work on next.
- Three prompts per model is a sample. The spread inside a model is visible in the
  min–max column, and it is large enough to matter for any budget claim.
- It does not compare against a mesh we generated, because G3 is not wired. What does
  exist is a quad layer over the downloads themselves: [docs/QUAD-LAYER.md](QUAD-LAYER.md)
  converts Hunyuan3D-2.1's pharaoh file into 17,270 quads and measures what that costs.
- `—` means unmeasured, not clean. Three of the ten models ship files too large for
  the edge map inside a script that has to finish.

## Why this is in the repository

Because a benchmark is only as good as the corpus it refuses to fake. The arena gives
real prompts and real vendor output under a licence that permits measurement; we take
the numbers and leave the meshes where they are.
