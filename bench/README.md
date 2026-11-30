# bench

A comparison run is three things: a corpus, two sets of exported meshes, and a
manifest that pairs them.

```
bench/
  manifest.<corpus>.<date>.json   # committed: what was compared, with which tool
  assets/                         # git-ignored: the meshes themselves
    ours/<id>.obj
    baseline/<id>.obj
  out/                            # git-ignored: scorecards
```

## Run one

```bash
openquads samples samples                 # fixtures, so the example manifest runs
openquads compare bench/manifest.example.json --md bench/out/report.md
```

## Write a real manifest

```json
{
  "corpus": "stone-30",
  "baseline_label": "Tripo P2.0 via API, 2026-11-28, quad output, 2000-face budget",
  "items": [
    { "id": "camera-01", "ours": "assets/ours/camera-01.obj", "baseline": "assets/baseline/camera-01.obj" }
  ]
}
```

Rules that make the numbers mean something:

1. **One row per asset, both sides exported to OBJ or ASCII PLY.** Convert GLB
   with Blender or `gltf-transform` before scoring, and put the converter command
   in the manifest's `baseline_label`.
2. **Same face budget on both sides.** A 2,000-face ours against a 25,000-face
   baseline measures the budget, not the method.
3. **Record the baseline tool, version, date and settings.** A scorecard without
   them is not reproducible.
4. **Keep the assets out of git.** They are usually licence-encumbered; see
   [../docs/COMPLIANCE.md](../docs/COMPLIANCE.md).
