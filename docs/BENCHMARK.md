# Benchmark protocol

The project's only claim is about **artist repair time at a fixed face budget**.
Everything in this document exists to make that claim falsifiable.

Two rules come first, because they decide whether any number here means anything:

1. **Report the corpus and the baseline version.** "We beat P2" is not a result.
   "Corpus `stone-30`, baseline `Tripo P2.0 via API on 2026-11-28`, 2,000-face
   budget, median repair 4.5 min vs 9.0 min over 20 assets" is.
2. **Publish the failures.** The per-asset table ships complete, including assets
   we lose. A scorecard with the bad rows deleted is marketing.

## 1. Corpus

Thirty assets, six categories, five each. The categories are chosen to break
different things, not to flatter the method:

| category | what it stresses | example |
| --- | --- | --- |
| hard-surface with holes | rings around apertures, hole-edge placement | camera shell, vented panel |
| thin shells and cloth | double-sided surfaces, seams, proximity | jacket, folded banner |
| organic / character | flow along limbs, pole placement | stylised bust |
| mechanical assembly | part separation, hard creases | bracket with bolts |
| creased hard surface | sharp-feature loops | chamfered toolbox |
| tall thin structures | anisotropy, density | lamp post, antenna |

Each asset needs: one reference image (for the full-pipeline mode), a written
face budget (500 / 2,000 / 5,000; 25,000 as a stretch tier), and — for the
fixed-geometry mode — a ground-truth mesh that both sides are allowed to see.
Ground truth never comes from a vendor API (see [COMPLIANCE.md](COMPLIANCE.md)).

## 2. Two comparison modes

**Mode A — fixed geometry (topology only).** Both sides receive the *same* input
mesh and the same face budget. This isolates the contribution this repository is
responsible for. Baseline family: QuadriFlow (Blender built-in), SQuadGen.

**Mode B — full pipeline (image → delivered asset).** Both sides start from the
same reference image and the same budget. This is the number a buyer cares about,
but it mixes geometry and topology error, so a Mode B result must be reported
next to the Mode A result of the same run.

Never compare a Mode A score against a Mode B score.

## 3. Automated metrics

All computed by `openquads.score.assess`, from a mesh file, deterministically.

| metric | definition | where |
| --- | --- | --- |
| quad ratio | quads / faces | `measurements.ratios.quad_ratio` |
| non-quad faces | triangles and n-gons, counted separately | `counts.triangles`, `counts.ngons` |
| winding consistency | share of two-face edges where the two faces traverse it in opposite directions | `ratios.winding_consistency` |
| non-manifold edges | edges with more than two incident faces | `counts.nonmanifold_edges` |
| degenerate faces | repeated corner, or area ≤ 1e-12 | `ratios.degenerate_ratio` |
| duplicate faces | two faces with the same vertex set | `ratios.duplicate_ratio` |
| non-planar quads | corner further than 2% of √(face area) from the best-fit plane | `ratios.nonplanar_quad_ratio` |
| irregular vertices | interior valence ≠ 4, boundary valence ∉ {2,3} | `ratios.irregular_interior_ratio` |
| closed strips | quad strips (edge-loop bands) that terminate nowhere | `strips.strip_closed_ratio` |
| strip coverage | share of quad faces belonging to at least one strip | `strips.strip_face_coverage` |
| UV coverage | share of a 64×64 atlas probe covered by UV faces | `uv.coverage` |
| texel density spread | coefficient of variation of √(3D area / UV area) | `uv.texel_density_cv` |

The 2% planarity tolerance and the 64×64 probe are constants in the code
(`metrics.PLANARITY_TOLERANCE`, `uv.GRID`) so a reader can disagree with them and
re-run.

### Pillars and composite

```
topology    = 100 · quad_ratio · winding_consistency · (1 − min(1, 10·nonmanifold_edges/edges))
geometry    = 100 · (1 − nonplanar_quad_ratio) · (1 − degenerate_ratio)
strips      = 0.5 · closed_strip_ratio + 0.5 · strip_face_coverage
valence     = 1 − irregular_ratio            (interior, blended with boundary when present)
editability = 100 · strips · (0.5 + 0.5 · valence)
texture     = 100 · uv_coverage · (1 − texel_density_cv) · (1 − out_of_range_ratio)   [0 when no UVs]

composite   = 0.35·topology + 0.30·geometry + 0.25·editability + 0.10·texture
```

Editability is multiplicative in its two halves on purpose: a perfect strip
layout studded with poles is not editable, and neither is a perfectly regular
grid where nothing closes into a ring. The weaker half dominates.

These weights are a convention of this benchmark. They are not a physical law,
and a different studio would weigh them differently — which is why the harness
prints every pillar.

## 4. The human edit probe (the primary metric)

Automated metrics are a proxy. Once per release, run the probe:

- **Tasks.** For each asset, the artist performs three edits in Blender:
  (1) enlarge one specified hole by a stated amount, (2) chamfer one specified
  edge, (3) bend one specified joint by a stated angle.
- **Blind.** Assets are presented in a random order with the origin hidden. The
  same artist does both sides; record who they are.
- **Record.** Seconds per task, and whether the edit was achievable at all
  without a repair step. "Had to rebuild the ring" is a failure, not a slow
  success.
- **Report.** Median and P95 repair minutes per asset, plus completion rate
  (share of the 3 edits done without repair).
- **Sample size.** 20 assets per face budget is enough to see a two-fold
  difference and too small to see 10%. Do not claim 10% wins.

Primary metric: **median repair minutes per asset at the same face budget.**
Everything else is supporting evidence.

## 5. Reporting template

```markdown
## <corpus> · <budget> · <mode A|B>
Baseline: <vendor / tool> <version> <date> <settings>
Ours: openquads <git sha>

| asset | faces | quads | topology | geometry | editability | texture | composite | Δ | repair min (ours) | repair min (base) |
...
Mean composite, win/tie/loss, median repair minutes, P95, completion rate.
Also list: every asset where we lost, and why (one sentence each).
```

## 6. Limitations

- **No ground-truth mesh for image inputs.** Mode B therefore cannot report
  Chamfer distance against truth; it reports self-consistency and, when a GT mesh
  exists (Mode A), geometry error against it.
- **Quad-dominant only.** A triangle mesh scores 0 on topology and editability by
  construction. That is intended: the benchmark is about quad production assets,
  not general mesh quality.
- **Strip definition assumes manifold-ish quad neighbourhoods.** Non-manifold
  fans terminate a strip; they are already penalised in the topology pillar.
- **UV coverage is a 64×64 probe**, so a few thin UV slivers can be missed. It is
  a budget check, not a UV-unwrapper grading tool.
- **OBJ, ASCII PLY and GLB.** GLB is read directly (`openquads.gltf`), since glTF
  cannot carry quads: a quad mesh arrives as triangle pairs and is scored as one.
  Draco-compressed files are still a conversion job, and converter command lines
  belong in the corpus manifest, not in a claim.
