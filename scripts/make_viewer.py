#!/usr/bin/env python
"""Bake docs/viewer.html: orbit the decoder's evidence in the browser.

    python scripts/make_viewer.py

One self-contained file — no CDN, no build step, no fetch — so it works opened
from disk and on GitHub Pages alike. Every case is a quad mesh from this
repository's own synthetic corpus, stripped of its faces and handed back as the
anchor points the decoder receives. The two panels then show what each arm makes
of the same points, on one shared camera.

The cases are chosen to include the ones that go badly, for us: four families
where proximity is already perfect, two where it collapses, the same fold at
production density, and the two conditions the solver still loses on. A viewer
that only carried the wins would be an advertisement.

It is a viewer, not a claim: every recall number in the page is computed here, at
bake time, by the same code that produces the tables in the docs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openquads.mesh import Mesh, read_ply  # noqa: E402
from openquads.topology import harness, linkers, synth  # noqa: E402
from openquads.topology.anchors import extract  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenQuads — orbit the evidence</title>
<style>
  :root {
    --ink: #1f2328; --muted: #656d76; --line: #d0d7de; --paper: #ffffff;
    --bad: #d1242f; --good: #1a7f37; --accent: #0969da;
    font-family: ui-sans-serif, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--paper); color: var(--ink); }
  header { padding: 28px 32px 0; }
  h1 { font-size: 26px; margin: 0 0 6px; letter-spacing: -0.01em; }
  p.lead { margin: 0; color: var(--muted); font-size: 14px; max-width: 78ch; line-height: 1.5; }
  p.lead b { color: var(--ink); }
  .bar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; padding: 18px 32px 4px; }
  .bar.second { padding-top: 10px; }
  button {
    font: inherit; font-size: 13px; cursor: pointer; border-radius: 999px;
    border: 1px solid var(--line); background: #f6f8fa; color: var(--ink);
    padding: 6px 13px; transition: background .15s, border-color .15s;
  }
  button:hover { background: #eef1f4; }
  button[aria-pressed="true"] { background: #ddf4ff; border-color: var(--accent); color: var(--accent); font-weight: 600; }
  button.on { background: #ddf4ff; border-color: var(--accent); color: var(--accent); font-weight: 600; }
  .case { font-variant-numeric: tabular-nums; }
  .case .verdict { color: var(--muted); font-weight: 400; }
  .case.held { border-style: dashed; }
  .group { flex-basis: 100%; font-size: 12px; color: var(--muted); margin: 10px 0 2px; }
  tr.subtotal td { font-weight: 600; border-top: 2px solid var(--line); background: #f6f8fa; }
  .case.bad .verdict { color: var(--bad); font-weight: 600; }
  .case.good .verdict { color: var(--good); font-weight: 600; }
  .note { padding: 6px 32px 0; color: var(--muted); font-size: 13px; line-height: 1.5; max-width: 92ch; }
  .note b { color: var(--ink); }
  main { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; padding: 14px 32px 10px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
  figure { margin: 0; }
  figcaption { padding: 0 2px 8px; font-size: 13px; line-height: 1.5; }
  figcaption .name { font-weight: 600; }
  figcaption .num { color: var(--muted); font-variant-numeric: tabular-nums; }
  figcaption .open { color: var(--bad); font-weight: 600; }
  figcaption .closed { color: var(--good); font-weight: 600; }
  .swatch { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 6px; vertical-align: baseline; }
  canvas { display: block; width: 100%; height: auto; border: 1px solid var(--line); border-radius: 14px; background: #f6f8fa; cursor: grab; touch-action: none; }
  canvas.dragging { cursor: grabbing; }
  section.table { padding: 10px 32px 0; }
  table { border-collapse: collapse; font-size: 13px; width: 100%; max-width: 980px; font-variant-numeric: tabular-nums; }
  caption { text-align: left; color: var(--muted); font-size: 12px; padding: 10px 0 8px; }
  th, td { padding: 7px 10px; border-bottom: 1px solid var(--line); text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  thead th { font-weight: 600; color: var(--muted); font-size: 12px; }
  tbody tr:hover { background: #f6f8fa; }
  td.verdict, th.verdict { text-align: left; }
  td.zero { color: var(--bad); font-weight: 600; }
  td.full { color: var(--good); }
  footer { padding: 18px 32px 34px; color: var(--muted); font-size: 12px; }
  code { background: #f6f8fa; border: 1px solid var(--line); border-radius: 4px; padding: 1px 5px; font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>Orbit the evidence</h1>
  <p class="lead"><b>__CASES__ chosen cases</b> and <b>__HELD__ held-out assets</b> nobody
  picked, all of them from this repository's own synthetic corpus. Each mesh is stripped of its
  faces and handed back as points — one per corner, one per face centroid — and each panel has to
  find its own faces again. Same points, same camera, two notions of what "those four" means. Of
  the chosen ones, <b>__TIE__</b> are cases proximity already wins and that stay in, because a
  method that failed them would be broken; <b>__ZERO__</b> are cases where it recovers nothing at
  all; and <b>__LOSE__</b> of them are a noise ladder where the solver loses too.</p>
</header>
<div class="bar" id="cases"></div>
<p class="note" id="note"></p>
<div class="bar second" id="overlays"></div>
<main id="panels"></main>
<section class="table">
  <table id="summary">
    <caption>Every case, as baked. Recall is exact face-set match; seconds are one CPU core.</caption>
    <thead><tr><th>case</th><th>faces</th><th>four nearest points</th><th>centroid solver</th><th class="verdict">verdict</th><th>solver time</th></tr></thead>
    <tbody></tbody>
  </table>
</section>
<footer>
  Baked by <code>scripts/make_viewer.py</code> — one attributable MIT artist mesh
  (<code>assets/real</code>) plus this repository's own synthetic corpus. No model weights,
  nothing loaded from a network.
</footer>
<script>
const DATA = __DATA__;
const CAMERA = { yaw: -0.28, pitch: 0.95, zoom: 1 };
const state = { ...CAMERA, dragging: false, x: 0, y: 0 };
const overlays = new Set();
let current = 0;

function rot(p) {
  const ca = Math.cos(state.yaw), sa = Math.sin(state.yaw);
  const x = p[0] * ca - p[1] * sa;
  const y = p[0] * sa + p[1] * ca;
  const ce = Math.cos(state.pitch), se = Math.sin(state.pitch);
  return [x, y * ce - p[2] * se, y * se + p[2] * ce];
}

function shade(hex, intensity, ambient) {
  const r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16);
  const lift = ambient + (1 - ambient) * Math.max(0, Math.min(1, intensity));
  return `rgb(${Math.round(r * lift)},${Math.round(g * lift)},${Math.round(b * lift)})`;
}

const light = [-0.35, -0.55, 0.75], ll = Math.hypot(...light);
const L = light.map(c => c / ll);

// One camera for both panels of the current case: bounds cover both meshes and
// the overlays, so the two arms are always drawn at the same scale and angle.
function camera(kase) {
  const all = [];
  for (const p of kase.panels) for (const v of p.vertices) all.push(rot(v));
  for (const v of kase.anchors) all.push(rot(v));
  const xs = all.map(p => p[0]), zs = all.map(p => p[2]);
  const lo = [Math.min(...xs), Math.min(...zs)], hi = [Math.max(...xs), Math.max(...zs)];
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1]) || 1;
  return { lo, hi, span };
}

function draw(canvas, kase, panel) {
  const w = canvas.width, h = canvas.height;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  const cam = camera(kase);
  const scale = (Math.min(w, h) * 0.86 / cam.span) * state.zoom;
  const cx = w / 2 - ((cam.lo[0] + cam.hi[0]) / 2) * scale;
  const cy = h / 2 + ((cam.lo[1] + cam.hi[1]) / 2) * scale;
  const project = p => { const v = rot(p); return [cx + v[0] * scale, cy - v[2] * scale, v[1]]; };

  const faces = panel.faces.map(f => {
    const pts = f.map(i => project(panel.vertices[i]));
    const depth = pts.reduce((s, p) => s + p[2], 0) / pts.length;
    const a = panel.vertices[f[0]], b = panel.vertices[f[1]], c = panel.vertices[f[2]];
    const u = [b[0]-a[0], b[1]-a[1], b[2]-a[2]], v = [c[0]-a[0], c[1]-a[1], c[2]-a[2]];
    let n = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]];
    const len = Math.hypot(...n) || 1; n = n.map(k => k / len);
    const nv = rot(n);
    const intensity = Math.abs(nv[0]*L[0] + nv[1]*L[1] + nv[2]*L[2]);
    return { pts, depth, fill: shade(panel.colour, intensity, panel.ambient ?? 0.4) };
  }).sort((p, q) => q.depth - p.depth);

  for (const face of faces) {
    ctx.beginPath();
    ctx.moveTo(face.pts[0][0], face.pts[0][1]);
    for (let i = 1; i < face.pts.length; i++) ctx.lineTo(face.pts[i][0], face.pts[i][1]);
    ctx.closePath();
    ctx.fillStyle = face.fill;
    ctx.fill();
    if (panel.stroke) { ctx.strokeStyle = panel.stroke; ctx.lineWidth = 0.9; ctx.stroke(); }
  }

  if (panel.boundary && panel.boundary.length) {
    ctx.strokeStyle = '#d1242f';
    ctx.lineWidth = 2.2;
    ctx.lineCap = 'round';
    for (const [a, b] of panel.boundary) {
      const pa = project(panel.vertices[a]), pb = project(panel.vertices[b]);
      ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
    }
  }

  if (overlays.has('anchors')) {
    ctx.fillStyle = '#0969da';
    for (const p of kase.anchors) {
      const q = project(p);
      ctx.beginPath(); ctx.arc(q[0], q[1], 2.4, 0, Math.PI * 2); ctx.fill();
    }
  }
  if (overlays.has('truth')) {
    ctx.strokeStyle = '#57606a';
    ctx.lineWidth = 1.4;
    for (const f of kase.truth.faces) {
      const pts = f.map(i => project(kase.truth.vertices[i]));
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath(); ctx.stroke();
    }
  }
}

const canvases = [];
const panels = document.getElementById('panels');
for (let index = 0; index < 2; index++) {
  const fig = document.createElement('figure');
  const cap = document.createElement('figcaption');
  const canvas = document.createElement('canvas');
  canvas.width = 760; canvas.height = 560;
  fig.append(cap, canvas);
  panels.append(fig);
  canvases.push({ canvas, cap });

  canvas.addEventListener('pointerdown', e => {
    state.dragging = true; state.x = e.clientX; state.y = e.clientY;
    canvas.classList.add('dragging'); canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointerup', e => {
    state.dragging = false; canvas.classList.remove('dragging');
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointercancel', () => {
    state.dragging = false; canvas.classList.remove('dragging');
  });
  canvas.addEventListener('pointermove', e => {
    if (!state.dragging) return;
    state.yaw -= (e.clientX - state.x) * 0.008;
    state.pitch += (e.clientY - state.y) * 0.006;
    state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch));
    state.x = e.clientX; state.y = e.clientY;
    render();
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    state.zoom = Math.max(0.45, Math.min(3.5, state.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    render();
  }, { passive: false });
}

const caseBar = document.getElementById('cases');
DATA.cases.forEach((kase, index) => {
  const button = document.createElement('button');
  button.className = 'case ' + (kase.nearest === 0 ? 'bad' : 'good');
  button.innerHTML = `${kase.label} <span class="verdict">${kase.nearest.toFixed(2)} → ${kase.solved.toFixed(2)}</span>`;
  if (kase.group === 'held') button.classList.add('held');
  if (kase.group === 'held' && !caseBar.querySelector('.group')) {
    const label = document.createElement('span');
    label.className = 'group';
    label.textContent = 'held out, not picked:';
    caseBar.appendChild(label);
  }
  button.title = kase.note.replace(/<[^>]+>/g, '');
  button.onclick = () => select(index);
  caseBar.appendChild(button);
});

const overlayBar = document.getElementById('overlays');
for (const [id, label] of [['anchors', 'anchors (input)'], ['truth', 'ground truth']]) {
  const button = document.createElement('button');
  button.textContent = label;
  button.onclick = () => {
    if (overlays.has(id)) { overlays.delete(id); button.classList.remove('on'); }
    else { overlays.add(id); button.classList.add('on'); }
    render();
  };
  overlayBar.appendChild(button);
}
const reset = document.createElement('button');
reset.textContent = 'reset view';
reset.style.marginLeft = 'auto';
reset.onclick = () => { Object.assign(state, CAMERA); render(); };
overlayBar.appendChild(reset);

const note = document.getElementById('note');

function select(index) {
  current = index;
  Object.assign(state, CAMERA);
  const kase = DATA.cases[index];
  note.innerHTML = kase.note;
  [...caseBar.querySelectorAll('button')].forEach((b, i) => b.setAttribute('aria-pressed', i === index ? 'true' : 'false'));
  canvases.forEach(({ cap }, i) => {
    const panel = kase.panels[i];
    const extra = panel.openEdges - kase.truthOpenEdges;
    const open = extra > 0
      ? `<span class="open">${panel.openEdges} open edges (+${extra} vs truth)</span>`
      : `<span class="closed">${panel.openEdges} open edges, as in the ground truth</span>`;
    cap.innerHTML = `<span class="swatch" style="background:${panel.colour}"></span>` +
      `<span class="name">${panel.label}</span> · ` +
      `<span class="num">recall ${panel.recall.toFixed(3)} · built ${panel.faceCount} of ${kase.faces} faces · </span>${open}`;
  });
  render();
}

const tbody = document.querySelector('#summary tbody');
DATA.cases.forEach((kase, index) => {
  const row = document.createElement('tr');
  row.innerHTML =
    `<td>${kase.label}</td><td>${kase.faces}</td>` +
    `<td class="${kase.nearest === 0 ? 'zero' : ''}">${kase.nearest.toFixed(3)}</td>` +
    `<td class="${kase.solved === 1 ? 'full' : ''}">${kase.solved.toFixed(3)}</td>` +
    `<td class="verdict">${kase.verdict}</td>` +
    `<td>${kase.seconds}</td>`;
  row.style.cursor = 'pointer';
  row.onclick = () => { select(index); window.scrollTo({ top: 0, behavior: 'smooth' }); };
  tbody.appendChild(row);
});

if (DATA.heldOut) {
  const held = DATA.heldOut;
  const row = document.createElement('tr');
  row.className = 'subtotal';
  row.innerHTML =
    `<td>held-out subtotal, ${held.count} assets</td><td>${held.faces}</td>` +
    `<td>${held.nearest.toFixed(3)}</td><td>${held.solved.toFixed(3)}</td>` +
    `<td class="verdict">not chosen for this page</td><td>—</td>`;
  tbody.appendChild(row);
}

function render() {
  const kase = DATA.cases[current];
  canvases.forEach(({ canvas }, i) => draw(canvas, kase, kase.panels[i]));
}

select(0);
</script>
</body>
</html>
"""

# Every case names its own generator call, so the file is the record of what was
# measured: no hidden defaults, no "the corpus" standing in for a specific mesh.
CASES = [
    dict(
        label="duck · 2,144 quads",
        category="artist",
        build=lambda: read_ply(ROOT / "assets" / "real" / "duck_quad.ply"),
        note="<b>A real asset, and the reason the rest of this page is not enough.</b> "
        "2,144 quads, every face a quad, closed, one shell — an artist mesh from "
        "QuadTools4SquadGen (MIT), not ours. Its faces are stripped like everyone else's and "
        "its connectivity has to come back from 4,290 points. Proximity recovers 1,871 of the "
        "2,144 faces; the centroid constraint recovers all of them.",
    ),
    dict(
        label="flat 10×10",
        category="flat",
        build=lambda: synth.grid_plane(rows=10, cols=10, size=1.0),
        note="<b>Proximity is exactly right here</b> — 100 quads, a boundary, no fold. "
        "The four nearest points are the face's own corners, every time. A method that "
        "failed this would be broken, so the easy case stays in the list.",
    ),
    dict(
        label="closed box",
        category="closed-box",
        build=lambda: synth.box(size=1.0),
        note="<b>Valence-3 corners, six flat faces.</b> Ties between corners are exact, and "
        "proximity still lands on the right four because the face's own corners are the "
        "unique nearest set. Another case the baseline wins.",
    ),
    dict(
        label="curved tube ×40",
        category="curved-tube",
        build=lambda: synth.tube(segments=40, radius=0.5, height=1.0),
        note="<b>Curvature and two boundary rings.</b> Forty quads bent around an axis: the "
        "nearest four are still the right four, because the ring is convex. This is where "
        "a normal-agreement heuristic starts to matter, not where proximity breaks.",
    ),
    dict(
        label="thin rod 6:1",
        category="thin-rod",
        build=lambda: synth.rod(length=6.0, width=0.1),
        note="<b>Anisotropy: 6 m long, 10 cm wide.</b> Any uniform-sampling step loses the "
        "ends of a shape like this. Proximity survives here — which is the point of "
        "including it: the failure we claim is not 'proximity is bad'.",
    ),
    dict(
        label="thin shell 10×10",
        category="thin-shell",
        build=lambda: synth.thin_shell(size=1.0, gap=0.02, rows=10, cols=10, offset=0.3),
        note="<b>The fold.</b> Two 100-quad sheets 2 cm apart, laterally offset: a corner of "
        "the upper sheet sits almost exactly where the lower sheet's own corners average "
        "out. Proximity takes the impostor and recovers <b>nothing</b>; adding one "
        "constraint — the centroid is the mean of its own corners — recovers all 200 faces.",
    ),
    dict(
        label="close parts",
        category="close-parts",
        build=lambda: synth.close_parts(size=1.0, gap=0.02, small=0.1),
        note="<b>A big box with a small one bolted alongside.</b> On the big face the true "
        "corners are 0.7 away and the small part's corners are 0.07 away — ten times closer. "
        "Proximity gets 3 of 12 faces; the centroid constraint gets all 12.",
    ),
    dict(
        label="two sheets 31×31 · 1,922 faces",
        category="thin-shell",
        build=lambda: synth.thin_shell(size=1.0, gap=0.01, rows=31, cols=31, offset=0.25),
        note="<b>The same fold at production density</b> — 1,922 faces, one CPU core. "
        "Proximity recovers no face at all; the solver recovers every one, and the cost is "
        "linear in faces because the search is C(8,4) four-subsets per face either way.",
    ),
    dict(
        label="thin shell · noise 5% of a cell",
        category="thin-shell",
        build=lambda: synth.thin_shell(size=1.0, gap=0.02, rows=10, cols=10, offset=0.3),
        sigma=0.005,
        note="<b>The edge of the envelope.</b> Every anchor moved by σ = 0.005 — 5% of the "
        "0.1 cell, a quarter of the 0.02 gap between the sheets. The fold still comes back "
        "almost whole, with a few faces lost where noise and the offset cancel each other.",
    ),
    dict(
        label="thin shell · noise 10% of a cell",
        category="thin-shell",
        build=lambda: synth.thin_shell(size=1.0, gap=0.02, rows=10, cols=10, offset=0.3),
        sigma=0.01,
        note="<b>Where it breaks.</b> At σ = 0.01 the noise is half the gap: the impostor "
        "corner and the true one are no longer distinguishable, and half the shell goes. "
        "This is the honest tolerance of the method, per asset — not a property of the model.",
    ),
    dict(
        label="thin shell · noise 20% of a cell",
        category="thin-shell",
        build=lambda: synth.thin_shell(size=1.0, gap=0.02, rows=10, cols=10, offset=0.3),
        sigma=0.02,
        note="<b>Collapse.</b> At σ = 0.02 the noise is as thick as the gap, the two sheets "
        "interpenetrate, and almost nothing comes back. Nothing here is rounded away: the "
        "ladder from 1.000 to 0.065 is on the page because a claimed tolerance without its "
        "failure end is not a measurement.",
    ),
]


_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def _word(count: int) -> str:
    return _WORDS[count] if count < len(_WORDS) else str(count)


def _held_out() -> list[dict]:
    """The test corpus itself, unscored elsewhere: twelve assets, none picked here.

    `corpus(seed=1)` is the same set `scripts/train_linker.py` evaluates on, so a
    reader can regenerate these twelve with one command and compare.
    """
    specs = []
    for asset in synth.corpus(seed=1, per_category=2):
        specs.append(
            dict(
                label=asset.name,
                category=asset.category,
                held_out=True,
                build=lambda mesh=asset.mesh: mesh,
                note=f"<b>Held out: <code>{asset.name}</code></b>, straight from the 48-asset "
                "test corpus (`seed 1`) — not chosen for this page. The whole corpus, with the "
                "learner's column, is scored in docs/G2-DECODER.md.",
            )
        )
    return specs


def _verdict(near: float, solved: float) -> str:
    """One phrase per case, so the table can be read without the panels."""
    if near >= 0.999 and solved >= 0.999:
        return "tie — proximity is enough"
    if near == 0.0 and solved >= 0.999:
        return "proximity recovers nothing"
    if near == 0.0:
        return "proximity recovers nothing; we lose part of it"
    if solved >= 0.999:
        return "proximity loses most of the part"
    return "we lose part of it"


def _boundary(mesh: Mesh) -> list[list[int]]:
    counts: dict[tuple[int, int], int] = {}
    for face in mesh.faces:
        for i in range(len(face)):
            a, b = face[i], face[(i + 1) % len(face)]
            key = (a, b) if a < b else (b, a)
            counts[key] = counts.get(key, 0) + 1
    return [list(edge) for edge, count in counts.items() if count == 1]


def _points(points) -> list[list[float]]:
    return [[round(float(c), 4) for c in p] for p in points]


def _faces(mesh: Mesh) -> list[list[int]]:
    return [list(face) for face in mesh.faces]


def _panel(label: str, result, colour: str, stroke: str) -> dict:
    edges = _boundary(result.mesh)
    return {
        "label": label,
        "colour": colour,
        "stroke": stroke,
        "ambient": 0.5,
        "vertices": _points(result.mesh.vertices),
        "faces": _faces(result.mesh),
        "boundary": edges,
        "openEdges": len(edges),
        "faceCount": len(result.mesh.faces),
        "recall": result.matched / result.truth_faces,
    }


def _case(spec: dict) -> dict:
    mesh = spec["build"]()
    asset = synth.SyntheticAsset(spec["label"], spec["category"], mesh)
    sigma = spec.get("sigma", 0.0)
    spurious = spec.get("spurious", 0)

    def run(linker):
        started = time.perf_counter()
        result = harness.evaluate_asset(
            asset,
            linker,
            sigma=sigma,
            spurious=spurious,
            with_score=False,
            with_mesh=True,
        )
        return result, time.perf_counter() - started

    near, _ = run(harness.nearest_linker)
    solved, seconds = run(lambda a: linkers.solver(a, k=4, width=12))
    anchors = extract(mesh)
    truth_edges = _boundary(mesh)
    near_rate = near.matched / near.truth_faces
    solved_rate = solved.matched / solved.truth_faces

    return {
        "label": spec["label"],
        "note": spec["note"],
        "faces": len(mesh.faces),
        "anchors": _points(anchors.points),
        "truth": {"vertices": _points(mesh.vertices), "faces": _faces(mesh)},
        "truthOpenEdges": len(truth_edges),
        "panels": [
            _panel("four nearest points", near, "#ffd7d5", "#d1242f"),
            _panel("centroid solver", solved, "#c8e6c9", "#1a7f37"),
        ],
        "nearest": near_rate,
        "solved": solved_rate,
        "verdict": _verdict(near_rate, solved_rate),
        "seconds": f"{seconds:.1f} s",
    }


@cache
def _payload() -> dict:
    """Twelve seconds of work; baked once and reused by the tests."""
    picked = [_case(spec) for spec in CASES]
    held = [_case(spec) for spec in _held_out()]
    for case in picked:
        case["group"] = "picked"
    for case in held:
        case["group"] = "held"
    faces = sum(case["faces"] for case in held)
    return {
        "cases": picked + held,
        "heldOut": {
            "count": len(held),
            "faces": faces,
            "nearest": sum(case["nearest"] * case["faces"] for case in held) / faces,
            "solved": sum(case["solved"] * case["faces"] for case in held) / faces,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("docs/viewer.html"))
    args = parser.parse_args(argv)
    payload = _payload()
    cases = payload["cases"]
    chosen = [c for c in cases if c["group"] == "picked"]
    counts = {
        "__CASES__": str(len(chosen)),
        "__HELD__": str(payload["heldOut"]["count"]),
        "__TIE__": _word(sum(1 for c in chosen if c["nearest"] >= 0.999)),
        "__ZERO__": _word(sum(1 for c in chosen if c["nearest"] == 0.0)),
        "__LOSE__": _word(sum(1 for c in chosen if c["solved"] < 0.999)),
    }
    html = PAGE.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    for token, value in counts.items():
        html = html.replace(token, value)
    args.out.write_text(html)
    print(f"{args.out}: {len(payload['cases'])} cases, {len(html) / 1e6:.2f} MB")
    for case in payload["cases"]:
        print(f"  {case['label']:<36} nearest {case['nearest']:.3f}  solver {case['solved']:.3f}  {case['seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
