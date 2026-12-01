# Roadmap

Each gate is a **stop or continue** decision, written so that failing it is
informative rather than merely disappointing. No gate is "train for longer".

## G0 — measurement layer · **done (v0.1)**

Ship a scorecard that two people can reproduce from the same files.

- [x] OBJ / ASCII PLY in, deterministic metrics out, no runtime dependencies
- [x] quad strips, UV coverage, planarity, winding, shells, genus
- [x] manifest-driven comparison against a baseline mesh
- [x] CI on Python 3.10–3.13, synthetic fixtures with hand-checked numbers

**Exit test:** a stranger runs `pytest` and `openquads compare` on the example
manifest and gets byte-identical numbers to CI.

## G1 — a pipeline that runs end to end

Wire TRELLIS.2 → (SQuadGen as the placeholder topology stage) → SUPRA-Tex, and
produce a scored asset per reference image.

- One 24 GB GPU, 20 reference images, three face budgets (500 / 2,000 / 5,000)
- Deliverable per asset: `asset.obj` (editable master) + `asset.glb` (preview)
  + a scorecard row
- Baselines on the same corpus: QuadriFlow at matched face count, SQuadGen

**Exit test:** ≥ 15 of 20 assets need no manual repair to open, select a ring and
perform the three probe edits — measured, not asserted. Fails if the pipeline
only works on the assets it was tuned on.

## G2 — the decoder experiment (the real fork in the road)

Given *correct* anchors (vertices + face centroids), recover the faces.

| step | what it proves | fails if | status |
| --- | --- | --- | --- |
| 2a. clean anchors | the representation is learnable at all | < 98% faces recovered on unseen assets | **passed** — 1.000 recall, 48/48 assets exact |
| 2b. perturbed anchors, hard negatives | it survives the errors a generator will make | thin-shell accuracy collapses below 90% while the mean stays high | **passed at σ ≤ 0.005** (0.993); 0.632 at σ = 0.02; noise + decoys together 0.746, still open |
| 2c. anchor ablation | whether centroids earn their keep | centroid coordinates make no difference — then the extra prediction stage is unjustified | **passed** — the centroid's mean or plane alone recovers 1.000 of the rig, while distance or normal agreement alone reproduces the baseline's 0.00 on the fold |

Numbers, ablations and the list of what is unverified: [G2-DECODER.md](G2-DECODER.md).
The gate was passed by the geometric arms (surface-aware shortlist + centroid
subset solver). The learned head reaches 0.996 on 192 varied assets and an RTX
4090 — level with the solver, on the same six procedural families, so it shows
capacity rather than transfer. Two earlier claims (a 1.000 from a corpus of
repeated meshes, and a set-level-head requirement) were withdrawn after
measurement; both withdrawals are in the document.

**Exit test:** at 2,000 faces, on unseen assets, "QuadriFlow anchors + learned
linker" beats QuadriFlow's own layout on the three edit probes by a margin an
artist can feel. If it does not, no amount of diffusion will rescue the
representation and the design goes back to 2b.

This gate costs days of one GPU, not months — which is the whole point of doing
it before anything generative.

## G3 — point generation at small scale

Replace the given anchors with predicted ones: octree-organised vertex diffusion
with face-budget conditioning, trained at the 500–5,000 face tier.

**Exit test:** end-to-end topology (no anchors given) scores within 5 composite
points of the G2 numbers on the same corpus. Beyond that gap, generation error
dominates and the effort belongs in the generator, not the linker.

## G4 — image conditioning and the 25,000-face tier

Attach the image encoder, push the budget to 25,000, and publish the first full
Mode B comparison under [docs/BENCHMARK.md](docs/BENCHMARK.md), including the
assets we lose.

**Exit test:** published scorecard + human probe, with the baseline named, dated
and reproduced from files.

## Deliberately not on the roadmap

- **Training on vendor API outputs.** Prohibited by their terms and corrosive to
  the claim. [COMPLIANCE.md](COMPLIANCE.md).
- **A hosted demo as the headline.** A demo that cannot be reproduced is not
  evidence. Weights and evaluation scripts first.
- **"Quad ratio 98%" as a result.** That is a means; repair minutes are the end.
