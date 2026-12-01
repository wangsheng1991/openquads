"""A minimal, dependency-free mesh model with OBJ / PLY readers.

Everything downstream (metrics, loops, UV checks) works on :class:`Mesh`, so the
measurement layer has no third-party dependencies: a reviewer can read the whole
path from file bytes to scorecard without trusting a black box.

glTF/GLB is read by :mod:`openquads.gltf` — not because a converter could not do
it, but because the comparison corpus (docs/ARENA-BASELINE.md) ships nothing else,
and a number measured after a conversion is a number about the converter.
Deliberately unsupported: Draco compression and everything with a material in it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]


@dataclass
class Mesh:
    """Polygon mesh: arbitrary n-gon faces, optional per-face-corner UVs."""

    vertices: list[Vec3]
    faces: list[tuple[int, ...]]
    uvs: list[Vec2] = field(default_factory=list)
    # One tuple per face, holding vertex-corner UV indices. Empty when the file
    # carries no UVs at all; a face without UVs keeps an empty tuple.
    face_uvs: list[tuple[int, ...]] = field(default_factory=list)
    source: str = ""

    def __post_init__(self) -> None:
        n = len(self.vertices)
        for index, face in enumerate(self.faces):
            if len(face) < 3:
                raise ValueError(f"face {index} has fewer than 3 corners: {face}")
            for corner in face:
                if not 0 <= corner < n:
                    raise ValueError(f"face {index} references vertex {corner}, mesh has {n}")
        if self.face_uvs and len(self.face_uvs) != len(self.faces):
            raise ValueError("face_uvs must be parallel to faces when present")

    # -- convenience -------------------------------------------------------

    @property
    def has_uvs(self) -> bool:
        return bool(self.uvs) and len(self.face_uvs) == len(self.faces) and all(
            len(u) == len(f) for u, f in zip(self.face_uvs, self.faces)
        )

    def referenced_vertices(self) -> set[int]:
        return {corner for face in self.faces for corner in face}

    def face_vertex_pairs(self) -> Iterable[tuple[int, int, int]]:
        """Yield (face_index, a, b) for every directed edge of every face."""
        for index, face in enumerate(self.faces):
            n = len(face)
            for i in range(n):
                yield index, face[i], face[(i + 1) % n]


# -- readers ---------------------------------------------------------------


def _num(token: str) -> float:
    return float(token)


def read_obj(path: str | Path) -> Mesh:
    """Parse the OBJ subset that mesh exporters actually emit.

    Handles ``v`` / ``vt`` / ``f``, the ``v/vt``, ``v//vn`` and ``v/vt/vn`` forms,
    negative (relative) indices, and n-gon faces.
    """
    vertices: list[Vec3] = []
    uvs: list[Vec2] = []
    faces: list[tuple[int, ...]] = []
    face_uvs: list[tuple[int, ...]] = []
    any_uv = False

    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line[0] == "#":
                continue
            head, _, rest = line.partition(" ")
            if head == "v":
                parts = rest.split()
                vertices.append((_num(parts[0]), _num(parts[1]), _num(parts[2])))
            elif head == "vt":
                parts = rest.split()
                u = _num(parts[0])
                v = _num(parts[1]) if len(parts) > 1 else 0.0
                uvs.append((u, v))
            elif head == "f":
                corners: list[int] = []
                corner_uvs: list[int] = []
                for token in rest.split():
                    bits = token.split("/")
                    vi = int(bits[0])
                    corners.append(vi - 1 if vi > 0 else len(vertices) + vi)
                    if len(bits) > 1 and bits[1]:
                        ti = int(bits[1])
                        corner_uvs.append(ti - 1 if ti > 0 else len(uvs) + ti)
                        any_uv = True
                if len(corners) >= 3:
                    faces.append(tuple(corners))
                    face_uvs.append(tuple(corner_uvs) if len(corner_uvs) == len(corners) else ())
    return Mesh(
        vertices=vertices,
        faces=faces,
        uvs=uvs if any_uv else [],
        face_uvs=face_uvs if any_uv else [],
        source=str(path),
    )


_PLY_TYPES = {
    "char": "b", "int8": "b",
    "uchar": "B", "uint8": "B",
    "short": "h", "int16": "h",
    "ushort": "H", "uint16": "H",
    "int": "i", "int32": "i",
    "uint": "I", "uint32": "I",
    "float": "f", "float32": "f",
    "double": "d", "float64": "d",
}


def _ply_header(raw: bytes) -> tuple[str, list[tuple[str, int, list[tuple[str, str, str]]]], int]:
    """Split the header into (format, [(element, count, properties)], body offset)."""
    marker = raw.find(b"end_header")
    if marker < 0:
        raise ValueError("PLY header has no end_header")
    end = raw.find(b"\n", marker)
    end = len(raw) if end < 0 else end + 1
    header = raw[:marker].decode("ascii", errors="replace")
    fmt = ""
    elements: list[tuple[str, int, list[tuple[str, str, str]]]] = []
    for line in header.splitlines():
        bits = line.split()
        if not bits:
            continue
        if bits[0] == "format" and len(bits) >= 2:
            fmt = bits[1]
        elif bits[0] == "element" and len(bits) >= 3:
            elements.append((bits[1], int(bits[2]), []))
        elif bits[0] == "property" and elements:
            props = elements[-1][2]
            if bits[1] == "list":
                props.append(("list", bits[2], bits[3]))
            else:
                props.append(("scalar", bits[1], bits[2]))
    return fmt, elements, end


def _read_binary_ply(raw: bytes, offset: int, elements, endian: str) -> Mesh:
    """Walk the element stream, keeping positions and face indices.

    Real quad assets arrive as binary PLY (hapPLY, VCGLIB), so this is the reader
    that actually gets used; it handles extra per-vertex properties by skipping
    them rather than assuming a fixed layout.
    """
    import struct

    vertices: list[Vec3] = []
    faces: list[tuple[int, ...]] = []
    position = offset
    for name, count, props in elements:
        if name == "vertex":
            layout = []
            for kind, a, b in props:
                if kind == "list":
                    raise ValueError("list property on vertices is not supported")
                layout.append((a, b))
            for _ in range(count):
                record: dict[str, float] = {}
                for type_name, prop_name in layout:
                    code = _PLY_TYPES[type_name]
                    (value,) = struct.unpack_from(endian + code, raw, position)
                    position += struct.calcsize(code)
                    record[prop_name] = value
                vertices.append(
                    (float(record.get("x", 0.0)), float(record.get("y", 0.0)), float(record.get("z", 0.0)))
                )
        elif name == "face":
            for _ in range(count):
                for kind, a, b in props:
                    if kind == "scalar":
                        code = _PLY_TYPES[a]
                        position += struct.calcsize(code)
                        continue
                    count_code = _PLY_TYPES[a]
                    index_code = _PLY_TYPES[b]
                    (n,) = struct.unpack_from(endian + count_code, raw, position)
                    position += struct.calcsize(count_code)
                    wrapped = struct.unpack_from(endian + ("%d%s" % (n, index_code)), raw, position)
                    position += struct.calcsize(index_code) * n
                    faces.append(tuple(int(i) for i in wrapped))
        else:
            # Unknown element: skip it only if every property is a scalar.
            for _ in range(count):
                for kind, a, b in props:
                    if kind == "list":
                        raise ValueError(
                            "cannot skip an element with list properties: %r" % (name,)
                        )
                    position += struct.calcsize(_PLY_TYPES[a])
    return Mesh(vertices=vertices, faces=faces)


def read_ply(path: str | Path) -> Mesh:
    """Parse ASCII or binary PLY (little- and big-endian)."""
    vertices: list[Vec3] = []
    faces: list[tuple[int, ...]] = []
    with open(path, "rb") as handle:
        raw = handle.read()
    if not raw.startswith(b"ply"):
        raise ValueError(f"{path}: not a PLY file")
    fmt, elements, body_start = _ply_header(raw)
    if fmt.startswith("binary"):
        endian = ">" if fmt.endswith("big_endian") else "<"
        mesh = _read_binary_ply(raw, body_start, elements, endian)
        return Mesh(vertices=mesh.vertices, faces=mesh.faces, source=str(path))
    if fmt != "ascii":
        raise ValueError(f"{path}: unsupported PLY format {fmt!r}")
    text = raw.decode("utf-8", errors="replace")
    header, _, body = text.partition("end_header\n")
    n_vertex = n_face = 0
    for line in header.splitlines():
        bits = line.split()
        if len(bits) >= 3 and bits[0] == "element":
            if bits[1] == "vertex":
                n_vertex = int(bits[2])
            elif bits[1] == "face":
                n_face = int(bits[2])
    rows = [row.split() for row in body.splitlines() if row.strip()]
    for row in rows[:n_vertex]:
        vertices.append((_num(row[0]), _num(row[1]), _num(row[2])))
    for row in rows[n_vertex : n_vertex + n_face]:
        count = int(row[0])
        faces.append(tuple(int(x) for x in row[1 : 1 + count]))
    return Mesh(vertices=vertices, faces=faces, source=str(path))


def read_mesh(path: str | Path) -> Mesh:
    """Dispatch on extension. OBJ, PLY and GLB are the supported inputs."""
    suffix = Path(path).suffix.lower()
    if suffix == ".obj":
        return read_obj(path)
    if suffix == ".ply":
        return read_ply(path)
    if suffix == ".glb":
        from .gltf import read_glb

        return read_glb(path)
    raise ValueError(f"{path}: unsupported extension {suffix!r} (supported: .obj, .ply, .glb)")


# -- writer ----------------------------------------------------------------


def to_obj(mesh: Mesh) -> str:
    """Serialise back to OBJ; used by tests and by the export-conformance check."""
    # repr() of a float is its shortest round-tripping form: an export/import cycle
    # must not move a vertex, or the comparison harness would be measuring the
    # writer rather than the asset.
    out: list[str] = [f"# openquads export of {len(mesh.faces)} faces"]
    out += [f"v {x!r} {y!r} {z!r}" for x, y, z in mesh.vertices]
    if mesh.has_uvs:
        out += [f"vt {u!r} {v!r}" for u, v in mesh.uvs]
        for face, face_uv in zip(mesh.faces, mesh.face_uvs):
            corners = " ".join(f"{vi + 1}/{ti + 1}" for vi, ti in zip(face, face_uv))
            out.append(f"f {corners}")
    else:
        out += ["f " + " ".join(str(i + 1) for i in face) for face in mesh.faces]
    return "\n".join(out) + "\n"


def write_mesh(mesh: Mesh, path: str | Path) -> None:
    target = Path(path)
    if target.suffix.lower() != ".obj":
        raise ValueError(f"{target}: only .obj export is supported")
    target.write_text(to_obj(mesh), encoding="utf-8")


# -- synthetic fixtures ----------------------------------------------------
# Generated in code rather than shipped as binaries: every number a test
# asserts can be read off the constructor call next to it.


def quad_cube(size: float = 1.0) -> Mesh:
    """Closed quad cube: 8 vertices, 6 quads, 12 edges, chi = 2."""
    h = size / 2.0
    vertices = [
        (-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h),
        (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h),
    ]
    faces = [
        (0, 3, 2, 1),  # back  (-z)
        (4, 5, 6, 7),  # front (+z)
        (0, 1, 5, 4),  # bottom(-y)
        (3, 7, 6, 2),  # top   (+y)
        (0, 4, 7, 3),  # left  (-x)
        (1, 2, 6, 5),  # right (+x)
    ]
    return Mesh(vertices=vertices, faces=faces)


def tri_cube(size: float = 1.0) -> Mesh:
    """The same cube triangulated: 12 triangles, quad_ratio 0."""
    quads = quad_cube(size).faces
    faces: list[tuple[int, ...]] = []
    for a, b, c, d in quads:
        faces.append((a, b, c))
        faces.append((a, c, d))
    return Mesh(vertices=quad_cube(size).vertices, faces=faces)


def quad_grid(rows: int = 4, cols: int = 4, size: float = 1.0) -> Mesh:
    """Open planar quad grid with UVs covering the unit square."""
    vertices: list[Vec3] = []
    uvs: list[Vec2] = []
    for r in range(rows + 1):
        for c in range(cols + 1):
            x = size * c / cols
            y = size * r / rows
            vertices.append((x, y, 0.0))
            uvs.append((c / cols, r / rows))
    faces: list[tuple[int, ...]] = []
    face_uvs: list[tuple[int, ...]] = []
    stride = cols + 1
    for r in range(rows):
        for c in range(cols):
            a = r * stride + c
            b = a + 1
            d = a + stride
            e = d + 1
            faces.append((a, b, e, d))
            face_uvs.append((a, b, e, d))  # vertex index doubles as UV index
    return Mesh(vertices=vertices, faces=faces, uvs=uvs, face_uvs=face_uvs)


def broken_mesh() -> Mesh:
    """A quad cube with one flipped face, one duplicated face and one degenerate face.

    The flip is applied in place rather than by appending a reversed copy: a
    reversed *duplicate* still meets its four neighbours winding-consistently,
    while a flipped face in the surface does not.
    """
    cube = quad_cube()
    faces = list(cube.faces)
    faces[2] = tuple(reversed(faces[2]))  # flipped in place: breaks 4 edge pairings
    faces.append(faces[0])                # duplicate
    faces.append((0, 0, 1, 2))            # repeated corner
    return Mesh(vertices=cube.vertices, faces=faces)
