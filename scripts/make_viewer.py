#!/usr/bin/env python
"""Bake docs/viewer.html: orbit the decoder's evidence in the browser.

    python scripts/make_viewer.py

One self-contained file — no CDN, no build step, no fetch — so it works opened
from disk and on GitHub Pages alike. The data is the same thin shell the decoder
experiment uses: the ground truth, the anchors it is handed, what proximity
builds, and what the centroid solver builds.

The page puts the two arms side by side on one shared camera: drag either panel
and both rotate together, so the difference you see is the geometry, never a
different viewpoint. The anchors and the ground truth are overlays you can switch
on top of both.

It is a viewer, not a claim: the recall numbers printed in the page come from the
same code that produces them in the docs, at bake time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openquads.mesh import Mesh  # noqa: E402
from openquads.topology import harness, linkers, synth  # noqa: E402
from openquads.topology.anchors import extract  # noqa: E402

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
  p.lead { margin: 0; color: var(--muted); font-size: 14px; max-width: 74ch; line-height: 1.5; }
  p.lead b { color: var(--ink); }
  .bar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; padding: 18px 32px 14px; }
  button {
    font: inherit; font-size: 13px; cursor: pointer; border-radius: 999px;
    border: 1px solid var(--line); background: #f6f8fa; color: var(--ink);
    padding: 7px 14px; transition: background .15s, border-color .15s;
  }
  button:hover { background: #eef1f4; }
  button[aria-pressed="true"] { background: #ddf4ff; border-color: var(--accent); color: var(--accent); font-weight: 600; }
  main { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; padding: 0 32px 10px; }
  @media (max-width: 820px) { main { grid-template-columns: 1fr; } }
  figure { margin: 0; }
  figcaption { padding: 0 2px 8px; font-size: 13px; line-height: 1.5; }
  figcaption .name { font-weight: 600; }
  figcaption .num { color: var(--muted); font-variant-numeric: tabular-nums; }
  figcaption .open { color: var(--bad); font-weight: 600; }
  figcaption .closed { color: var(--good); font-weight: 600; }
  .swatch { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 6px; vertical-align: baseline; }
  canvas { display: block; width: 100%; height: auto; border: 1px solid var(--line); border-radius: 14px; background: #f6f8fa; cursor: grab; touch-action: none; }
  canvas.dragging { cursor: grabbing; }
  footer { padding: 14px 32px 34px; color: var(--muted); font-size: 12px; }
  code { background: #f6f8fa; border: 1px solid var(--line); border-radius: 4px; padding: 1px 5px; font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>Orbit the evidence</h1>
  <p class="lead">One quad mesh, stripped of its faces, handed back as <b>__ANCHORS__ points</b> —
  one per corner, one per face centroid. Each panel below gets the same points and has to find
  its own faces again. Drag either panel: both share a camera, so nothing but the geometry differs.</p>
</header>
<div class="bar" id="bar"></div>
<main id="panels"></main>
<footer>
  Baked by <code>scripts/make_viewer.py</code> from this repository's own synthetic corpus —
  no third-party asset, no model weights, nothing loaded from a network.
</footer>
<script>
const DATA = __DATA__;
const CAMERA = { yaw: -0.28, pitch: 0.95, zoom: 1 };
const state = { ...CAMERA, dragging: false, x: 0, y: 0 };
const overlays = new Set();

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

// One camera for both panels: bounds are the union of every panel and overlay.
function camera() {
  const all = [];
  for (const p of DATA.panels) for (const v of p.vertices) all.push(rot(v));
  for (const o of DATA.overlays) {
    const verts = o.vertices || o.points || [];
    for (const v of verts) all.push(rot(v));
  }
  const xs = all.map(p => p[0]), zs = all.map(p => p[2]);
  const lo = [Math.min(...xs), Math.min(...zs)], hi = [Math.max(...xs), Math.max(...zs)];
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1]) || 1;
  return { lo, hi, span };
}

const light = [-0.35, -0.55, 0.75], ll = Math.hypot(...light);
const L = light.map(c => c / ll);

function draw(canvas, panel) {
  const w = canvas.width, h = canvas.height;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  const cam = camera();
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
    return { pts, depth, fill: shade(panel.colour, intensity, panel.ambient ?? 0.38) };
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
    ctx.lineWidth = 2.4;
    ctx.lineCap = 'round';
    for (const [a, b] of panel.boundary) {
      const pa = project(panel.vertices[a]), pb = project(panel.vertices[b]);
      ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
    }
  }

  for (const o of DATA.overlays) {
    if (!overlays.has(o.id)) continue;
    if (o.points) {
      ctx.fillStyle = o.colour;
      for (const p of o.points) {
        const q = project(p);
        ctx.beginPath(); ctx.arc(q[0], q[1], o.radius || 2.4, 0, Math.PI * 2); ctx.fill();
      }
    } else {
      ctx.strokeStyle = o.colour;
      ctx.lineWidth = 1.6;
      for (const f of o.faces) {
        const pts = f.map(i => project(o.vertices[i]));
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
        ctx.closePath(); ctx.stroke();
      }
    }
  }
}

const canvases = [];
const panels = document.getElementById('panels');
for (const panel of DATA.panels) {
  const fig = document.createElement('figure');
  const cap = document.createElement('figcaption');
  const extra = panel.openEdges - DATA.stats.truthOpenEdges;
  const open = extra > 0
    ? `<span class="open">${panel.openEdges} open edges (+${extra} vs truth)</span>`
    : `<span class="closed">${panel.openEdges} open edges, as in the ground truth</span>`;
  cap.innerHTML = `<span class="swatch" style="background:${panel.colour}"></span>` +
    `<span class="name">${panel.label}</span> · ` +
    `<span class="num">recall ${panel.recall.toFixed(3)} · ${panel.faceCount} faces · </span>${open}`;
  const canvas = document.createElement('canvas');
  canvas.width = 720; canvas.height = 560;
  fig.append(cap, canvas);
  panels.append(fig);
  canvases.push({ canvas, panel });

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

const bar = document.getElementById('bar');
for (const o of DATA.overlays) {
  const button = document.createElement('button');
  button.textContent = o.label;
  button.setAttribute('aria-pressed', 'false');
  button.onclick = () => {
    if (overlays.has(o.id)) { overlays.delete(o.id); button.setAttribute('aria-pressed', 'false'); }
    else { overlays.add(o.id); button.setAttribute('aria-pressed', 'true'); }
    render();
  };
  bar.appendChild(button);
}
const reset = document.createElement('button');
reset.textContent = 'reset view';
reset.style.marginLeft = 'auto';
reset.onclick = () => {
  Object.assign(state, CAMERA);
  render();
};
bar.appendChild(reset);

function render() { for (const { canvas, panel } of canvases) draw(canvas, panel); }
render();
</script>
</body>
</html>
"""


def _boundary(mesh: Mesh) -> list[list[int]]:
    counts: dict[tuple[int, int], int] = {}
    for face in mesh.faces:
        for i in range(len(face)):
            a, b = face[i], face[(i + 1) % len(face)]
            key = (a, b) if a < b else (b, a)
            counts[key] = counts.get(key, 0) + 1
    return [list(edge) for edge, count in counts.items() if count == 1]


def _faces(mesh: Mesh) -> list[list[int]]:
    return [list(face) for face in mesh.faces]


def _payload() -> dict:
    shell = synth.thin_shell(size=1.0, gap=0.02, rows=3, cols=3, offset=0.3)
    asset = synth.SyntheticAsset("thin-shell", "thin-shell", shell)
    near = harness.evaluate_asset(asset, harness.nearest_linker, with_score=False, with_mesh=True)
    solved = harness.evaluate_asset(
        asset, lambda a: linkers.solver(a, k=4, width=12), with_score=False, with_mesh=True
    )
    anchors = extract(shell)

    def panel(label: str, result, colour: str, stroke: str, ambient: float) -> dict:
        edges = _boundary(result.mesh)
        return {
            "label": label,
            "colour": colour,
            "stroke": stroke,
            "ambient": ambient,
            "vertices": [list(v) for v in result.mesh.vertices],
            "faces": _faces(result.mesh),
            "boundary": edges,
            "openEdges": len(edges),
            "faceCount": len(result.mesh.faces),
            "recall": result.matched / result.truth_faces,
        }

    return {
        "panels": [
            panel("four nearest points", near, "#ffd7d5", "#d1242f", 0.5),
            panel("centroid solver", solved, "#c8e6c9", "#1a7f37", 0.5),
        ],
        "overlays": [
            {
                "id": "anchors",
                "label": "anchors (input)",
                "kind": "points",
                "colour": "#0969da",
                "points": [list(p) for p in anchors.points],
                "radius": 2.6,
            },
            {
                "id": "truth",
                "label": "ground truth",
                "kind": "edges",
                "colour": "#57606a",
                "vertices": [list(v) for v in shell.vertices],
                "faces": _faces(shell),
            },
        ],
        "stats": {
            "anchors": len(anchors.points),
            "faces": len(shell.faces),
            "truthOpenEdges": len(_boundary(shell)),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("docs/viewer.html"))
    args = parser.parse_args(argv)
    payload = _payload()
    html = PAGE.replace("__DATA__", json.dumps(payload)).replace("__ANCHORS__", str(payload["stats"]["anchors"]))
    args.out.write_text(html)
    print(f"{args.out}: {len(payload['panels'])} panels, {len(payload['overlays'])} overlays")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
