# The quad layer a download can get

The claim this project aims at — *at the same face budget, our quads need less repair than
the triangles an image-to-3D API returns* — needs two things that do not exist yet: our own
image-to-3D vertices (G3), and a quad layout over them. This page is about the second half,
and it starts with a result that was supposed to be easy and was not.

## The decoder cannot close the gap on its own

`linkers.solver` recovers a layout from **anchors**: one point per vertex with its normal,
one per face centroid with the normal. Both sets are *predictions* a generator has to make.
The tempting shortcut is to keep the generated vertices and sample the centroids off the
surface at the target budget, and that shortcut fails. Measured on the artist duck
(`assets/real/duck_quad.ply`, 2,144 quads, vertices kept exactly, budget kept exactly):

| centroid placement | faces matched | shells | boundary edges | composite |
| --- | --- | --- | --- | --- |
| the true face centres (the G2 result) | **1.000** | 1 | 0 | 86.5 |
| area-uniform surface samples | 0.046 | 353 | 3,322 | 57.1 |
| the same, after 6 rounds of relaxation | 0.046 | 352 | 3,324 | 57.3 |

Relaxation is the interesting failure, because it is the obvious fix: the solver's own
objective is `mean(corners) == centroid`, so move every centroid onto the mean of the four
corners it was just handed and solve again. Six rounds move nothing. The random placement is
already a fixed point of its own objective — four corners that average to a random point are
easy to find; the constraint is satisfied by *overlapping* quads, and overlap is what the
assembly step then refuses (`edge_overused` 626 of 2,144). A layout is not implied by its
points; it has to be predicted.

Both rows rerun, offline, on the asset in this repository:

    python scripts/quad_from_points.py --mesh assets/real/duck_quad.ply            # 0.046
    python scripts/quad_from_points.py --mesh assets/real/duck_quad.ply --mode relax  # still 0.046

So this repository cannot yet produce a quad mesh *from scratch* on a photo. What it can do
is take the triangles the vendors already ship and give them the quad layer they do not.

## Pairing: 76–79% of a real download is half a quad already

`openquads.topology.pairing` removes diagonals. For every interior edge, decide whether the
two triangles make one acceptable quad — normals agreeing to within 60°, corners within
0.35·√area of a common plane, shortest side at least 15% of the longest, no self-crossing —
then take the best-scoring pairs first and leave the rest alone. The ordering is
deterministic, so the same file converts the same way twice.

Sanity check on a mesh whose answer is known: the duck's 2,144 quads, fan-triangulated into
4,288 triangles and handed back blindly, come back as **1,986 quads (92.6%)**, still one
closed shell with no boundary and no non-manifold edge.

Then the real thing — the same photo prompt, three vendor downloads, one file each,
downloaded for the measurement and deleted:

| download | triangles in | faces out | quads | quads per face | surface lost | shells | boundary | non-manifold |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Hunyuan3D-2.1 | 40,000 | 22,730 | 17,270 | **76.0%** | −0.29% | 15 → 15 | 0 → 0 | 0 → 0 |
| Meshy-6 | 299,306 | 167,416 | 131,890 | **78.8%** | −0.16% | 1 → 1 | 37 → 37 | 42 → 42 |
| TRELLIS.2-4B | 297,746 | 166,213 | 131,533 | **79.1%** | −0.00% | 1 → 1 | 0 → 0 | 0 → 0 |

![The same download, with its diagonals taken out](figures/quad-layer.svg)

Three readings.

1. **The diagonal is a format artefact, not information.** Three quarters of the faces in a
   commercial reconstruction are one half of a quad, and the pairing rules are geometry
   alone — no learning, no tuning per model, under 10 s for 300,000 triangles in pure Python.
2. **The area cost is the honest part.** A quad is flat where its two triangles met at an
   angle, so pairing loses 0.16–0.29% of the surface on the two curved reconstructions. On
   TRELLIS.2-4B's sheet the loss is exactly zero, which is also a check on the converter:
   a planar surface must pair without losing anything, and does.
3. **It fixes faces, not topology.** Shells, boundary edges and non-manifold edges pass
   straight through — 15 shells in, 15 out; 42 non-manifold edges in, 42 out. The layer is
   not a repair.

## What this is not

- **Not a remesher.** It cannot change the face budget; it halves the face count because a
  quad covers two triangles. "Give me 8,000 quads" is still unsupported.
- **Not edge flow.** A quad-dominant mesh an artist can subdivide needs loops that follow the
  form; this has none of that. It is the mesh Blender's *Tris to Quads* would hand back,
  measured rather than described.
- **Not generation.** The photo → mesh step is still somebody else's model. Closing that is
  G3, and it is a training job, not a wiring job — the anchors table above is the reason.
- **Not a quality claim about a vendor.** Same rule as everywhere else in this repository:
  the numbers describe a file, and a file is not an artist's opinion.

## Reproduce

    python scripts/quad_layer.py --model Hunyuan3D-2.1 \
        --prompt A_photograph_of_a_portrait_of_a_statue_of_a_pharaoh_wearing_steampunk_glasses \
        --svg docs/figures/quad-layer.svg --obj /tmp/pharaoh.obj

    python scripts/quad_layer.py --mesh assets/real/duck_quad.ply

The duck is in the repository, so the 92.6% round trip runs offline. The vendor rows need the
download; the file is measured and deleted (docs/COMPLIANCE.md §4), and only our own quad
mesh, if written, is ours to keep.
