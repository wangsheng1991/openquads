# SQuadGen as a baseline, measured by our own card

SQuadGen is the quad-layout half of the chain this project aims at (image → geometry
→ quad layout → texture), and it is open source and MIT licensed. So instead of
arguing about it, we run it, score its output with `openquads score`, and publish
the table — including the two assets where it broke.

Everything on this page was produced on one RTX 4090 by the commands at the bottom.
No vendor API was called; no asset outside the two MIT repositories was used.

## What was run

| | |
| --- | --- |
| checkpoint | `microsoft/SQuadGen`, `ckpts/sqvae_geomae.safetensors` + `ckpts/sqdiffuse.safetensors` (3.9 GB) |
| script | `infer_sqdiffuse.py`, `--res 8192 --n_gen 2 --use_latent_smoothing 1` |
| quad extraction | `QuadTools/build/QuadExtraction` (built from source), `--ringsize=8 -a 150 -t 0.1 -s 3 -r 15` |
| inputs | 6 meshes from the repo's own `examples/test_data` (MIT), 2 seeds each |
| hardware | 1 × RTX 4090 24 GB, peak 18.5 GB; 96-core host, one core used for extraction |
| software | Python 3.10.22, torch 2.9.1+cu128, nvdiffrast 0.4.0 built for sm_89 |

## The baseline

`purity` is quads / faces as we read the file; `fratio_n` and `eratio_n` are
QuadTools' own loop-simplicity numbers for the same mesh; `s` is SQuadGen's
sampling time, not the whole run.

| asset | faces | quads | purity | composite | topo | geom | edit | fratio_n | eratio_n | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `3_holes` seed 0 | 3,232 | 3,232 | 1.00 | 84.2 | 100.0 | 80.9 | 99.6 | 0.701 | 0.772 | 114 |
| `3_holes` seed 1 | 2,048 | 2,048 | 1.00 | 80.9 | 100.0 | 70.2 | 99.2 | 0.076 | 0.360 | 124 |
| `blockLP` seed 0 | 4,896 | 4,896 | 1.00 | 89.3 | 100.0 | 98.0 | 99.5 | 0.807 | 0.858 | 109 |
| `blockLP` seed 1 | 5,376 | 5,376 | 1.00 | 89.7 | 100.0 | 99.3 | 99.6 | 1.000 | 1.000 | 119 |
| `fandisk` seed 0 | 6,304 | 6,304 | 1.00 | 89.2 | 100.0 | 97.6 | 99.5 | 0.145 | 0.363 | 149 |
| `fandisk` seed 1 | 5,088 | 5,088 | 1.00 | 89.4 | 100.0 | 98.4 | 99.4 | 0.099 | 0.330 | 139 |
| `fertility` seed 0 | 8,544 | 8,544 | 1.00 | 83.9 | 100.0 | 80.1 | 99.5 | 0.209 | 0.407 | 159 |
| `fertility` seed 1 | 8,608 | 8,608 | 1.00 | 83.7 | 100.0 | 79.5 | 99.4 | 0.125 | 0.349 | 143 |
| `trim_star_14k` seed 0 | 7,392 | 7,392 | 1.00 | 89.1 | 100.0 | 97.4 | 99.5 | 0.246 | 0.426 | 129 |
| `trim_star_14k` seed 1 | 5,632 | 5,632 | 1.00 | 88.8 | 100.0 | 96.4 | 99.5 | 0.291 | 0.462 | 119 |

Mean composite **86.8** over the ten layouts, mean sampling time **130 s** per
layout at `res 8192`.

![Two cards, two verdicts](figures/squadgen-baseline.svg)

Three things this table says, in the order they matter for a claim.

1. **The topology pillar is saturated.** Every layout is 100% quads, closed, with no
   non-manifold edges. There is no room to win on "is it a quad mesh" — the honest
   competition is geometry quality, loop flow, and whether the mesh can be edited.
2. **Loop flow is where the variance is.** QuadTools' `FratioN` ranges from 0.076 to
   1.000 on the *same* method with a different seed, while our editability pillar
   stays at ~99.5. The two cards are measuring different things: ours asks "can an
   artist grab a closed strip", theirs counts torus-like loops that close on
   themselves. A clean all-quad mesh can score 0.15 on theirs and 99.5 on ours. Any
   public claim should quote both, or neither.
3. **There is no face budget.** Output density is decided by the input mesh and the
   model: 2,048 to 8,608 faces for the same six-asset family, and there is no
   argument for a target count. A user who wants "2,000 quads for this asset" does
   not get to ask. That is a real product gap to fill, not a number to beat.

## Where it broke

| asset | what happened | reading |
| --- | --- | --- |
| `dragon0` seeds 0 and 1 | `QuadExtraction` **segfaults** (exit 139), no output, no message | a dense organic scan kills the C++ extractor instead of degrading — the run still reports `quad_extraction_time` as if it succeeded |
| `3_holes` seed 1 | composite 80.9, geometry 70.2, `FratioN` 0.076 | the same asset with seed 0 scores 84.2 / 0.70 — the layout quality is seed-dependent |

The segfault is the more useful finding. `infer_sqdiffuse.py` writes a
`timing.json` with a plausible extraction time either way, so a batch run silently
loses 2 of 12 samples unless the exit code is checked. That is now a rule for our
own harness: **a stage that fails must fail loudly.**

## Our decoder, fed their layouts

The obvious next question: if SQuadGen hands us a layout, what do we lose decoding
it? We strip the connectivity of each layout, keep one point per vertex with its
normal and one per face centroid, add 1% positional noise (σ as a fraction of the
mean edge length — the accuracy band G3 upstream has to hit), and rebuild with the
solver at shortlist width 12.

| layout | faces | recall (solver) | recall (4 nearest) | their card | our card | our shells | our boundary edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `3_holes` 0 | 3,232 | 0.816 | 0.589 | 84.2 | 66.1 | 114 | 1,634 |
| `3_holes` 1 | 2,048 | 0.729 | 0.356 | 80.9 | 63.9 | 91 | 1,522 |
| `blockLP` 0 | 4,896 | 0.992 | 0.940 | 89.3 | 83.2 | 7 | 110 |
| `blockLP` 1 | 5,376 | **1.000** | 0.954 | 89.7 | 89.6 | 1 | 0 |
| `fandisk` 0 | 6,304 | 0.935 | 0.742 | 89.2 | 73.5 | 77 | 1,322 |
| `fandisk` 1 | 5,088 | 0.943 | 0.753 | 89.4 | 73.5 | 60 | 1,026 |
| `fertility` 0 | 8,544 | 0.939 | 0.812 | 83.9 | 68.5 | 65 | 1,360 |
| `fertility` 1 | 8,608 | 0.917 | 0.729 | 83.7 | 66.9 | 81 | 2,016 |
| `trim_star_14k` 0 | 7,392 | 0.948 | 0.842 | 89.1 | 73.5 | 54 | 1,102 |
| `trim_star_14k` 1 | 5,632 | 0.941 | 0.786 | 88.8 | 72.8 | 67 | 1,134 |

Mean recall **0.916**, mean composite **73.2** against their **86.8**, over 57,120
faces. At `blockLP` seed 1 the rebuild is exact and the card does not move at all
(89.7 → 89.6). Everywhere else:

- **Editability is the pillar that collapses** (99.5 → ~46), not topology or
  geometry. One dropped face splits a strip, and a strip that no longer closes
  drops the whole ring out of the editability count. Recall of 0.93 reads like "a
  few faces missing"; on the card it reads like "the flow is broken".
- **Shell count is the damage meter.** One closed shell becomes 54–114 open ones,
  with 1,000–2,000 boundary edges. That is what an artist would spend the day
  stitching, and it is the number to optimise, not recall.
- **Recall tracks layout irregularity, not size.** `blockLP` (4.9k–5.4k faces,
  regular flow) rebuilds whole; `3_holes` (2.0k–3.2k faces) is the worst at 0.73 —
  the smaller mesh is the harder one.

So the honest position today: **our decoder reproduces a SQuadGen layout exactly
one time in ten and loses ~8% of faces otherwise, and the loss lands on the pillar
artists feel most.** Beating the extractor is not the next milestone; making a
rebuild keep the surface closed is.

## Reproducing it

Hardware traps that cost real time, recorded so the next run does not pay again:

- `nvdiffrast` ships no wheel for this stack: build it from source with the system
  CUDA toolkit and pin the arch — `CUDA_HOME=/usr/local/cuda-12.8
  TORCH_CUDA_ARCH_LIST=8.9 pip install --no-build-isolation .` (a `nvcc` in
  `/usr/local/cuda-12.8/bin` is easy to miss if `which nvcc` says nothing).
- `QuadTools` needs `cmake` and `CGAL-devel`; on Rocky 9 the package is
  `CGAL-devel`, not `cgal-devel`.
- `huggingface.co` is reset from some hosts; `HF_ENDPOINT=https://hf-mirror.com`
  fetched the checkpoints. The two YAMLs came from a direct `resolve/main` URL —
  the `resolve-cache` route answered 503.

```bash
python infer_sqdiffuse.py --input_filelist list.json --results_dir results \
  --ae_config squadgen/network/config/sqvae_geomae.yaml \
  --ae_pth checkpoints/ckpts/sqvae_geomae.safetensors \
  --model_config squadgen/network/config/sqdiffuse.yaml \
  --model_pth checkpoints/ckpts/sqdiffuse.safetensors \
  --name base6 --n_gen 2 --res 8192 --is_skip 0 --use_latent_smoothing 1

# their baseline, scored by us
python scripts/squadgen_baseline.py results/base6

# our rebuild of the same layouts, and its card. One directory per layout: the
# export is named after the input file, so a shared directory would overwrite it.
for f in results/base6/*/gen_*/extracted_quad.ply; do
  id=$(echo "$f" | sed 's|.*/base6/||; s|/extracted_quad.ply||; s|/|_|')
  python scripts/g2_real.py "$f" --quads-only --noise 0.01 --export "rebuild/$id"
  openquads score "rebuild/$id/extracted_quad_solver.obj"
done
```

## What this does not measure

- **Not a pipeline comparison.** SQuadGen generates a layout from a triangle mesh;
  our solver consumes a layout. We have no layout generator yet — that is G3
  (`TRELLIS.2` → points → our decoder, see [ROADMAP.md](ROADMAP.md)).
- **Not a texture comparison.** `SUPRA-Tex` has not been run; the texture pillar is
  0.0 on every row above because these PLYs carry no UVs.
- **Not a human edit probe.** The composite is a benchmark convention. Before any
  public "less rework" claim, the edit probe in [BENCHMARK.md](BENCHMARK.md) has to
  run on the same assets.
- **Ten layouts is ten layouts.** Two seeds × six assets, all from one MIT example
  set. The variance between seeds (`3_holes`: 84.2 vs 80.9) is larger than some of
  the gaps being discussed, so no ranking should be drawn from this table alone.
