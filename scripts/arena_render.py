#!/usr/bin/env python
"""Render three arena downloads to PNG, at the size they arrive in.

    python scripts/arena_render.py --out docs/figures

The arena corpus ships triangles, so these meshes cannot go through the quad
decoder's viewer — that page compares two ways of rebuilding a *quad* layout. What
they can do is show what a download is at native density: one photograph prompt
answered by 33,460 triangles (TRELLIS), 40,000 (Hunyuan3D-2.1) and 299,306 (Meshy-6).

Meshes are downloaded to a temporary directory, rendered by the system Chrome in
headless mode, and deleted. What lands in the repository is the PNG — a picture of an
MIT-licensed asset, attributed in docs/ARENA-BASELINE.md — not the asset itself.

The painter is the same flat-shaded canvas the interactive viewer uses. It is written
out into a throwaway HTML file per mesh: the SVG path in `make_figures.py` would emit
one polygon per triangle, which at 300,000 triangles is not a document, it is a
hostage note.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openquads.gltf import read_glb  # noqa: E402

DATASET = "https://huggingface.co/datasets/3d-arena/3d-arena/resolve/main/outputs"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PROMPT = "A_photograph_of_a_portrait_of_a_statue_of_a_pharaoh_wearing_steampunk_glasses"
ASSETS = ["TRELLIS", "Hunyuan3D-2.1", "Meshy-6"]
WIDTH, HEIGHT = 760, 620

PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
html, body { margin: 0; padding: 0; background: #f6f8fa; overflow: hidden; }
canvas { display: block; }
</style></head><body>
<canvas id="c" width="__W__" height="__H__"></canvas>
<script>
const mesh = __DATA__;
const canvas = document.getElementById('c');
const gl = canvas.getContext('webgl2', { antialias: true, preserveDrawingBuffer: true });
const W = canvas.width, H = canvas.height;

// Perspective camera framed on the bounding sphere: this is a look at the asset,
// not a beauty shot, so it is one fixed three-quarter view for every model.
const pos = mesh.v;
const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
for (const p of pos) for (let i = 0; i < 3; i++) {
  if (p[i] < min[i]) min[i] = p[i];
  if (p[i] > max[i]) max[i] = p[i];
}
const centre = [0, 1, 2].map(i => (min[i] + max[i]) / 2);
const radius = Math.max(1e-6, Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2);
// glTF is Y-up by convention and the corpus follows it; a PLY or OBJ out of a
// modelling package is usually Z-up, so the axis travels with the mesh.
const UP = mesh.up;
const yaw = 0.65, pitch = 0.38;
const dist = radius / Math.sin(Math.PI / 8) * 1.02;
const eye = [
  centre[0] + dist * Math.cos(pitch) * Math.sin(yaw),
  centre[1] - dist * Math.cos(pitch) * Math.cos(yaw),
  centre[2] + dist * Math.sin(pitch),
];

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}
function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function normalize(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// Column-major, as WebGL wants it: m[column * 4 + row].
function lookAt(eye, at, up) {
  const f = normalize([at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]]);
  const s = normalize(cross(f, up));
  const u = cross(s, f);
  return new Float32Array([
    s[0], u[0], -f[0], 0,
    s[1], u[1], -f[1], 0,
    s[2], u[2], -f[2], 0,
    -dot(s, eye), -dot(u, eye), dot(f, eye), 1,
  ]);
}
function multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = sum;
    }
  }
  return out;
}
const mvp = multiply(perspective(Math.PI / 4, W / H, dist * 0.01, dist * 10), lookAt(eye, centre, UP));

const vs = `#version 300 es
in vec3 a_pos;
in vec3 a_normal;
uniform mat4 u_mvp;
out vec3 v_normal;
void main() { v_normal = a_normal; gl_Position = u_mvp * vec4(a_pos, 1.0); }`;
const fs = `#version 300 es
precision highp float;
in vec3 v_normal; out vec4 outColor;
void main() {
  vec3 n = normalize(v_normal);
  float d = abs(dot(n, normalize(vec3(-0.4, -0.5, 0.76))));
  float lift = 0.34 + 0.66 * d;
  outColor = vec4(vec3(0.78, 0.82, 0.88) * lift, 1.0);
}`;

function compile(type, source) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, source); gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
  return sh;
}
const program = gl.createProgram();
gl.attachShader(program, compile(gl.VERTEX_SHADER, vs));
gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(program);
gl.useProgram(program);
gl.uniformMatrix4fv(gl.getUniformLocation(program, 'u_mvp'), false, mvp);

const positions = new Float32Array(pos.length * 3);
for (let i = 0; i < pos.length; i++) { positions[i * 3] = pos[i][0]; positions[i * 3 + 1] = pos[i][1]; positions[i * 3 + 2] = pos[i][2]; }
const indices = new Uint32Array(mesh.f);

const positionBuffer = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
const indexBuffer = gl.createBuffer();
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
const normals = new Float32Array(mesh.n.length * 3);
for (let i = 0; i < mesh.n.length; i++) { normals[i * 3] = mesh.n[i][0]; normals[i * 3 + 1] = mesh.n[i][1]; normals[i * 3 + 2] = mesh.n[i][2]; }
const normalBuffer = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
gl.bufferData(gl.ARRAY_BUFFER, normals, gl.STATIC_DRAW);
const normalAttribute = gl.getAttribLocation(program, 'a_normal');
gl.enableVertexAttribArray(normalAttribute);
gl.vertexAttribPointer(normalAttribute, 3, gl.FLOAT, false, 0, 0);

const attribute = gl.getAttribLocation(program, 'a_pos');
gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
gl.enableVertexAttribArray(attribute);
gl.vertexAttribPointer(attribute, 3, gl.FLOAT, false, 0, 0);
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);

gl.clearColor(0.965, 0.973, 0.980, 1.0);
gl.enable(gl.DEPTH_TEST);
gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_INT, 0);
document.title = 'ready ' + mesh.faces;
</script></body></html>
"""


def fetch(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "openquads-arena-render"})
    with urllib.request.urlopen(request, timeout=300) as response:
        destination.write_bytes(response.read())


def mesh_json(path: Path) -> dict:
    import math

    mesh = read_glb(path)
    flat: list[int] = []
    for face in mesh.faces:
        # Fan-triangulate: arena files are already triangles, but a quad mesh (the
        # duck fixture, or any OBJ someone points this at) must not lose its second half.
        for i in range(1, len(face) - 1):
            flat.extend((face[0], face[i], face[i + 1]))

    # Area-weighted vertex normals: one flat normal per triangle bands a smooth
    # surface into stripes, and the point of these images is that the shape reads.
    normals = [[0.0, 0.0, 0.0] for _ in mesh.vertices]
    for i in range(0, len(flat), 3):
        a, b, c = (mesh.vertices[flat[i + k]] for k in range(3))
        u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        v = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        for k in range(3):
            target = normals[flat[i + k]]
            target[0] += n[0]
            target[1] += n[1]
            target[2] += n[2]
    rounded = []
    for n in normals:
        length = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) or 1.0
        rounded.append([round(n[0] / length, 3), round(n[1] / length, 3), round(n[2] / length, 3)])
    return {
        "v": [[round(x, 4) for x in vertex] for vertex in mesh.vertices],
        "n": rounded,
        "f": flat,
        "faces": len(mesh.faces),
        # glTF is Y-up; a quad asset out of a modelling package is usually Z-up.
        "up": [0, 1, 0] if path.suffix.lower() == ".glb" else [0, 0, 1],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if not Path(CHROME).exists():
        print(f"no browser at {CHROME}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for model in ASSETS:
            print(f"{model}: downloading", flush=True)
            local = work / f"{model}.glb"
            fetch(f"{DATASET}/{urllib.parse.quote(f'{model}/{args.prompt}.glb')}", local)
            entry = mesh_json(local)
            page = work / f"{model}.html"
            page.write_text(
                PAGE.replace("__DATA__", json.dumps(entry, separators=(",", ":")))
                .replace("__W__", str(WIDTH))
                .replace("__H__", str(HEIGHT))
            )
            shot = args.out / f"arena-{model.lower().replace('.', '')}.png"
            result = _shot(page, shot)
            if result != 0:
                return result
            print(f"{model}: {entry['faces']:,} triangles -> {shot}", flush=True)
    return 0


def _shot(page: Path, out: Path) -> int:
    import subprocess

    command = [
        CHROME,
        "--headless",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        f"--window-size={WIDTH},{HEIGHT}",
        "--virtual-time-budget=30000",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        f"--screenshot={out}",
        page.resolve().as_uri(),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if not out.exists():
        print(result.stderr[-800:], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
