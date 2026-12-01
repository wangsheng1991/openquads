from __future__ import annotations

import pytest

from openquads.mesh import Mesh, quad_cube, quad_grid, read_mesh, to_obj, tri_cube, write_mesh


def test_quad_cube_shape():
    cube = quad_cube()
    assert len(cube.vertices) == 8
    assert len(cube.faces) == 6
    assert all(len(face) == 4 for face in cube.faces)
    assert not cube.has_uvs


def test_tri_cube_shape():
    cube = tri_cube()
    assert len(cube.vertices) == 8
    assert len(cube.faces) == 12
    assert all(len(face) == 3 for face in cube.faces)


def test_obj_roundtrip_keeps_uvs(tmp_path):
    grid = quad_grid(rows=3, cols=2)
    target = tmp_path / "grid.obj"
    write_mesh(grid, target)
    again = read_obj_roundtrip(target)
    assert len(again.faces) == len(grid.faces)
    assert again.has_uvs
    assert again.vertices == grid.vertices


def read_obj_roundtrip(target):
    return read_mesh(target)


def test_obj_parser_handles_slash_forms_and_relative_indices(tmp_path):
    text = "\n".join(
        [
            "v 0 0 0",
            "v 1 0 0",
            "v 1 1 0",
            "v 0 1 0",
            "vt 0 0",
            "vt 1 0",
            "vt 1 1",
            "vt 0 1",
            "vn 0 0 1",
            "f 1/1/1 2/2/1 3/3/1 4/4/1",
            "f -4 -3 -2",
        ]
    )
    target = tmp_path / "inline.obj"
    target.write_text(text, encoding="utf-8")
    mesh = read_mesh(target)
    assert mesh.faces[0] == (0, 1, 2, 3)
    assert mesh.faces[1] == (0, 1, 2)
    assert mesh.face_uvs[0] == (0, 1, 2, 3)
    # A face without UVs keeps an empty tuple rather than a wrong one.
    assert mesh.face_uvs[1] == ()


def test_mesh_validates_indices():
    with pytest.raises(ValueError):
        Mesh(vertices=[(0, 0, 0)], faces=[(0, 1, 2)])
    with pytest.raises(ValueError):
        Mesh(vertices=[(0, 0, 0), (1, 0, 0), (1, 1, 0)], faces=[(0, 1)])


def test_unsupported_extension_is_rejected(tmp_path):
    target = tmp_path / "thing.stl"
    target.write_bytes(b"solid")
    with pytest.raises(ValueError, match="unsupported extension"):
        read_mesh(target)


def test_to_obj_is_parseable(tmp_path):
    target = tmp_path / "cube.obj"
    target.write_text(to_obj(quad_cube()), encoding="utf-8")
    again = read_mesh(target)
    assert len(again.faces) == 6
