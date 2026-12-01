"""The GLB reader, tested on fixtures this repository builds itself.

No third-party file: a GLB is a header, a JSON chunk and a binary chunk, and the
tests write those bytes directly so the reader is checked against the spec rather
than against whatever a converter happened to emit.
"""

from __future__ import annotations

import json
import struct

import pytest

from openquads.gltf import ShortRead, declared_bbox, read_glb, read_header
from openquads.metrics import measure


def write_glb(path, positions, triangles, indexed=True, node=None):
    """One mesh, one node, one primitive — the smallest legal GLB."""
    blob = b"".join(struct.pack("<3f", *p) for p in positions)
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": len(blob)}]
    accessors = [
        {
            "bufferView": 0,
            "componentType": 5126,
            "count": len(positions),
            "type": "VEC3",
            "min": [min(p[i] for p in positions) for i in range(3)],
            "max": [max(p[i] for p in positions) for i in range(3)],
        }
    ]
    if indexed:
        index_blob = b"".join(struct.pack("<H", i) for i in triangles)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(index_blob)})
        accessors.append({"bufferView": 1, "componentType": 5123, "count": len(triangles), "type": "SCALAR"})
        blob += index_blob
        primitive = {"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}
    else:
        primitive = {"attributes": {"POSITION": 0}, "mode": 4}

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node or {"mesh": 0}],
        "meshes": [{"primitives": [primitive]}],
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(blob)}],
    }
    payload = json.dumps(gltf).encode()
    payload += b" " * (-len(payload) % 4)
    binary = blob + b"\0" * (-len(blob) % 4)

    body = (
        struct.pack("<II", len(payload), 0x4E4F534A)
        + payload
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    return path


CUBE = [
    (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
    (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
]
CUBE_TRIS = [
    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
    1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
]


def test_reads_an_indexed_cube(tmp_path):
    mesh = read_glb(write_glb(tmp_path / "cube.glb", CUBE, CUBE_TRIS))
    assert len(mesh.vertices) == 8
    assert len(mesh.faces) == 12
    counts = measure(mesh)["counts"]
    assert counts["boundary_edges"] == 0
    assert counts["shells"] == 1
    assert counts["shells_closed"] == 1


def test_unindexed_positions_are_welded_back_together(tmp_path):
    """glTF splits vertices at every UV seam; topology has to start after the weld."""
    soup = [CUBE[i] for i in CUBE_TRIS]
    mesh = read_glb(write_glb(tmp_path / "soup.glb", soup, CUBE_TRIS, indexed=False))
    assert len(mesh.vertices) == 8
    assert len(mesh.faces) == 12
    assert measure(mesh)["counts"]["boundary_edges"] == 0


def test_node_transform_is_applied(tmp_path):
    node = {"mesh": 0, "translation": [10.0, 0.0, 0.0], "scale": [2.0, 2.0, 2.0]}
    mesh = read_glb(write_glb(tmp_path / "moved.glb", CUBE, CUBE_TRIS, node=node))
    xs = sorted({round(v[0], 6) for v in mesh.vertices})
    # scale is applied first, then the translation: -1 -> -2 + 10 = 8
    assert xs[0] == 8.0 and xs[-1] == 12.0


def test_a_prefix_is_enough_to_read_the_declared_box(tmp_path):
    """The census never downloads a file whole: header + JSON chunk must be enough."""
    data = write_glb(tmp_path / "cube.glb", CUBE, CUBE_TRIS).read_bytes()
    json_size = struct.unpack_from("<I", data, 12)[0]
    gltf, length = read_header(data[: 20 + json_size])
    assert length == len(data)
    low, high = declared_bbox(gltf)
    assert low == (-1.0, -1.0, -1.0) and high == (1.0, 1.0, 1.0)


def test_a_prefix_that_cuts_the_json_chunk_is_refused(tmp_path):
    data = write_glb(tmp_path / "cube.glb", CUBE, CUBE_TRIS).read_bytes()
    json_size = struct.unpack_from("<I", data, 12)[0]
    # Half a JSON chunk parses as nothing; it must not parse as a smaller mesh.
    with pytest.raises(ShortRead):
        read_header(data[: 20 + json_size // 2])


def test_a_file_that_is_not_a_glb_is_rejected(tmp_path):
    path = tmp_path / "nope.glb"
    path.write_bytes(b"not a glb at all")
    with pytest.raises(ValueError):
        read_glb(path)
