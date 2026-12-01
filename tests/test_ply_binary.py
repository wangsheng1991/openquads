from __future__ import annotations

import struct

from openquads.mesh import read_mesh, read_ply


def _binary_ply(path, faces, extra_vertex_properties=True):
    """Write a little-endian binary PLY with face lists, the format real assets use."""
    vertex_properties = "property float x\nproperty float y\nproperty float z\n"
    if extra_vertex_properties:
        # Real exporters add normals and colours; the reader must skip them.
        vertex_properties += "property float nx\nproperty float ny\nproperty float nz\n"
        vertex_properties += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex 4\n{vertex_properties}"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    body = bytearray()
    for x, y, z in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)):
        body += struct.pack("<fff", x, y, z)
        if extra_vertex_properties:
            body += struct.pack("<fff", 0.0, 0.0, 1.0)
            body += struct.pack("<BBB", 255, 128, 0)
    for face in faces:
        body += struct.pack("<B", len(face))
        body += struct.pack("<%di" % len(face), *face)
    path.write_bytes(header.encode("ascii") + bytes(body))


def test_binary_ply_round_trip_on_a_quad(tmp_path):
    path = tmp_path / "quad-binary.ply"
    _binary_ply(path, [(0, 1, 2, 3)])
    mesh = read_ply(path)
    assert len(mesh.vertices) == 4
    assert list(mesh.faces) == [(0, 1, 2, 3)]
    assert mesh.vertices[2] == (1.0, 1.0, 0.0)


def test_binary_ply_skips_extra_vertex_properties(tmp_path):
    # Without skipping nx/ny/nz/rgb the body would be misaligned and the faces
    # would decode as garbage rather than as (0,1,2,3).
    path = tmp_path / "quad-binary-extra.ply"
    _binary_ply(path, [(0, 1, 2, 3), (3, 2, 1, 0)], extra_vertex_properties=True)
    mesh = read_mesh(path)
    assert list(mesh.faces) == [(0, 1, 2, 3), (3, 2, 1, 0)]
    assert all(len(face) == 4 for face in mesh.faces)


def test_ascii_ply_still_reads(tmp_path):
    path = tmp_path / "quad-ascii.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\n"
        "property float x\nproperty float y\nproperty float z\n"
        "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        "0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n"
    )
    mesh = read_ply(path)
    assert list(mesh.faces) == [(0, 1, 2, 3)]
