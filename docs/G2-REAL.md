# G2 on real quad layouts

The synthetic rig answers "does the representation work on shapes we invented".
This page answers the question a public claim actually needs: **on a quad layout a
human made, how much of it comes back from anchors alone?**

Nothing here is trained. The decoder gets one point per vertex with its normal,
one point per face centroid with the face normal, and a face budget equal to the
number of faces. Connectivity is thrown away and has to be rebuilt.

## Assets

Both from MIT-licensed repositories, downloaded and kept local — not committed and
not redistributed, per [COMPLIANCE.md](COMPLIANCE.md):

| asset | source | faces | all quads |
| --- | --- | --- | --- |
| `duck_quad.ply` | `xueyuhanlang/QuadTools4SquadGen` (MIT), `samples/` | 2,144 | yes |
| `59a7e911…ply` | `microsoft/SQuadGen` (MIT), `examples/` | 13,764 | yes |

Real assets arrive as **binary** PLY, which the reader did not support until this
step; it now parses little- and big-endian binary PLY and skips the extra
per-vertex properties (normals, colours) that exporters write.

## Results (exact face-set match against the original layout)

| asset | faces | four nearest points | solver, width 8 | solver, width 12 | solver time |
| --- | --- | --- | --- | --- | --- |
| `duck_quad.ply` | 2,144 | 0.873 (1,871) | 0.997 (2,138) | **1.000 (2,144)** | 8 s |
| `59a7e911…ply` | 13,764 | 0.453 (6,238) | 0.887 (12,216) | **0.950 (13,080)** | 146 s |

Two things to read from that table.

1. **Real layouts are harder than the rig.** The synthetic corpus is 1.000 at
   every width; a 13,764-face artist mesh is 0.950. Real layouts are denser,
   irregular, and contain non-planar quads and high-valence poles — exactly the
   cases the six procedural families do not produce.
2. **The tuned constant was wrong, and the data said so.** The solver's shortlist
   width defaulted to 8 because it was chosen on the rig, where 8 and 12 are
   indistinguishable. On the real mesh, 8 leaves **8.8% of faces with their true
   corners outside the candidate set** — unreachable at any score. Width 12
   recovers most of that; width 16 costs three times the search and is slightly
   worse (0.992 against 0.994 on a 3,000-face subset). The default is now 12, for
   `C(12,4) = 495` subsets per face.

## Where the remaining loss is (3,000-face subset of the 13,764, width 12)

| stage | faces lost | reading |
| --- | --- | --- |
| candidate generation | 5 | true corners not among the 12 nearest normal-aligned points |
| scoring | 11 | the four were in the set, the wrong four won |
| assembly | 1 | the right four were built, then rejected — the other 13 rejections (`duplicate_face` 9, `edge_overused` 5) were of wrong faces anyway |
| **total** | **17 of 3,000** | 2,983 matched |

At width 12 the residual is mostly **scoring** (11 faces), not candidate
generation (5) and not assembly (1). The scanner is throwing away a candidate that
was present, which is a different failure from the synthetic rig's, where the
constraints were either load-bearing or irrelevant and assembly did the rejecting.

## Noise: how much upstream error the decoder survives

Noise is expressed as a fraction of the **mean edge length**, because a fraction
of the bounding box says nothing useful — on the duck, 0.5% of the diagonal is
already a tenth of an edge. Two error models, both run on real assets:

- **independent** — vertices and centroids perturbed separately. This is what a
  generator that predicts both will actually do.
- **consistent** — centroids recomputed from the perturbed vertices, so the mean
  constraint still holds exactly. An upper bound.

| asset | noise | independent | consistent |
| --- | --- | --- | --- |
| duck (2,144) | clean | 1.000 | 1.000 |
| duck | 1% of edge | 0.999 | 1.000 |
| duck | 2% | 0.994 | 1.000 |
| duck | 5% | 0.890 | 1.000 |
| duck | 10% | 0.628 | 0.987 |
| SQuadGen layout (13,764) | clean | 0.950 | — |
| SQuadGen layout | 2% of edge | **0.760** | — |

Two readings, one uncomfortable:

1. **The tolerance is not a constant.** At 2% edge noise the 2,144-face asset
   loses 0.6 points and the 13,764-face one loses 19. A dense, irregular layout
   has far less margin, so "the decoder survives generator error" is a
   per-asset claim, not a property.
2. **Independent error is the realistic model and the worse one.** At 5% the gap
   between independent and consistent is a full 11 points: a generator whose
   centroids do not come from its own vertices pays for it.

For G3 this sets the bar: upstream vertex error must stay near **1–2% of the mean
edge**, or the decoder starts losing faces faster than the generator's own
geometry error would suggest.

## Which half of the input hurts

The anchors carry two independent predictions: where the vertices are, and where
the face centroids are. A generator can be good at one and bad at the other, and
the two failures reach the linker by different routes — a misplaced corner breaks
its own faces, a misplaced centroid corrupts the objective that picks the four
corners in the first place. Separating them says where the next training budget
belongs.

![Which half of the input hurts](figures/noise-split.svg)

Same σ on whichever half is being blamed, the other half exact, seed fixed, width
12 (`--noise-target vertices|centroids|both`):

| asset | faces | σ | vertices only | centroids only | both |
| --- | ---: | --- | ---: | ---: | ---: |
| `duck` (artist) | 2,144 | 1% | 0.9991 | 0.9995 | 0.9991 |
| `duck` (artist) | 2,144 | 2% | 0.9977 | 0.9818 | 0.9935 |
| artist layout | 13,764 | 1% | **0.9121** | 0.8624 | 0.8888 |
| artist layout | 13,764 | 2% | **0.8179** | 0.7653 | 0.7603 |
| SQuadGen `blockLP` s1 | 5,376 | 1% | 1.0000 | 0.9996 | 1.0000 |
| SQuadGen `blockLP` s1 | 5,376 | 2% | 0.9994 | 0.9942 | 0.9980 |
| SQuadGen `3_holes` s1 | 2,048 | 1% | **0.7451** | 0.7046 | 0.7290 |
| SQuadGen `3_holes` s1 | 2,048 | 2% | **0.6797** | 0.6201 | 0.6333 |

1. **Centroid error costs 4–6 points more than the same error on vertices**, on
   every asset that still has headroom. On the dense artist layout at 2% it is
   0.765 against 0.818; on the small irregular layout at 2% it is 0.620 against
   0.680. Assets that are already saturated (`blockLP` at 1.000, the duck at
   0.999) do not separate them — there is nothing left to lose.
2. **The `both` column is not the sum.** It sits between the two arms because
   `both` gives centroids half the error: a centroid is the mean of four corners,
   so it inherits a smaller error than the corners it is the mean of. Read the
   three columns as "who is to blame", not as an additive budget.
3. **What this does not say.** It measures positional error on a layout that is
   already correct. It is not evidence about whether a *generator's* points — as
   opposed to a perturbed artist's — admit a clean quad flow. A layout whose
   vertices sit on the right surface but wrong for loops fails for a reason no
   noise model reproduces.

## What this changes

- **The claim now has real-asset evidence**: with given anchors, 100% of a
  2,144-quad artist layout and 95.0% of a 13,764-quad one come back exactly. That
  is the number that matters for "the representation is not the bottleneck".
- **The synthetic 1.000 was optimistic about real data** by about five points at
  scale. The synthetic tables stay as they are, with this page beside them.
- **Speed is now a product problem, not a research one.** 146 s for 13,764 faces
  on one core is `O(faces × points)` in the shortlist. A uniform grid or k-d tree
  removes it; until then the tool is fine for assets under ~5k faces.

## What is still missing

- **Two assets, one source family.** Both come from research repositories built
  for a quad-layout paper. Neither is a consumer image-to-3D output, which is the
  distribution that matters.
- **No generator-placed vertices.** Every arm here perturbs a layout a human or
  SQuadGen already laid out. Nothing yet feeds points from a V-Flow stage
  (LATO.2) or a point generator and asks whether *those* points carry a clean
  quad flow — the question that decides the next training budget.
- **No triangles.** Both assets are all quads; mixed meshes are untested here.

## Reproduce

```bash
python scripts/g2_real.py path/to/asset.ply                  # width 12, default
python scripts/g2_real.py path/to/asset.ply --width 8
python scripts/g2_real.py path/to/asset.ply --limit 3000
python scripts/g2_real.py path/to/asset.ply --noise 0.01 --noise-target centroids
```
