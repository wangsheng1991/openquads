"""A GLB reader, because the comparison corpus only ships GLB.

`mesh.py` used to say that GLB was a converter problem, not a measurement
problem. That held while every asset arrived as OBJ or PLY. The arena corpus
(docs/ARENA-BASELINE.md) ships nothing else, and converting it first would mean
publishing numbers about the converter rather than about the file.

What this reads: the JSON chunk and the binary chunk, every TRIANGLES primitive of
every mesh reachable from the scene, with node transforms applied and positions
welded. What it ignores, on purpose: materials, textures, animations, morph
targets, and every primitive mode that is not TRIANGLES — a measurement layer does
not need a shader.

glTF cannot carry quads. A quad mesh exported to GLB arrives as triangle pairs,
and this reader returns them as triangles. That is a property of the format, not
of the model, and the docs say so.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

from .mesh import Mesh, Vec3

_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942
_COMPONENT = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class ShortRead(ValueError):
    """The byte prefix stops before the JSON chunk ends — fetch more, do not measure.

    A census over a remote corpus reads the first few kilobytes of each file. A
    prefix that happens to cut the JSON chunk in half must not come back as a
    smaller mesh; it has to say it is incomplete.
    """


def read_header(data: bytes) -> tuple[dict, int]:
    """Parse the JSON chunk out of a **prefix** of a GLB; the geometry is never touched.

    GLB puts the JSON chunk first, so every accessor's declared ``count`` and
    ``min``/``max`` is readable without the binary chunk — which is what makes a
    bounding-box census over 2,300 remote files cheaper than one 300 MB download.
    Returns ``(gltf, length)`` where ``length`` is the file size the header claims.
    """
    if len(data) < 20:
        raise ShortRead(f"prefix of {len(data)} bytes is too short for a GLB header")
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"not a GLB (magic {magic!r})")
    if version != 2:
        raise ValueError(f"GLB version {version}, only 2 is supported")
    size, kind = struct.unpack_from("<II", data, 12)
    if kind != _JSON_CHUNK:
        raise ValueError(f"first chunk is not JSON ({kind:#x})")
    if len(data) < 20 + size:
        raise ShortRead(f"prefix holds {len(data)} bytes, the JSON chunk needs {20 + size}")
    return json.loads(data[20 : 20 + size].decode("utf-8")), length


def declared_bbox(gltf: dict) -> tuple[Vec3, Vec3] | None:
    """Union of the declared POSITION bounds of every TRIANGLES primitive.

    Nodal transforms are **not** applied, because none of the files this is used on
    carries one that moves a bound: on three arena files the declared box matched
    the built one to four decimals. Local space is enough for a ratio.
    """
    low = [float("inf")] * 3
    high = [float("-inf")] * 3
    seen = 0
    for mesh in gltf.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            if primitive.get("mode", 4) != 4:
                continue
            accessor = gltf["accessors"][primitive["attributes"]["POSITION"]]
            if "min" not in accessor or "max" not in accessor:
                continue
            seen += 1
            for axis in range(3):
                low[axis] = min(low[axis], accessor["min"][axis])
                high[axis] = max(high[axis], accessor["max"][axis])
    if not seen:
        return None
    return (low[0], low[1], low[2]), (high[0], high[1], high[2])


def count_triangles(path: str | Path) -> int:
    """Triangles in a GLB, read from the accessors — the geometry is never built.

    Cheap enough to run on files that are too large to weld, which is what makes
    the face-budget column in docs/ARENA-BASELINE.md complete.
    """
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"{path}: not a version-2 GLB")
    gltf, _ = _chunks(data, length)
    total = 0
    for mesh in gltf.get("meshes", []):
        for primitive in mesh["primitives"]:
            if primitive.get("mode", 4) != 4:
                continue
            key = primitive["indices"] if "indices" in primitive else primitive["attributes"]["POSITION"]
            total += gltf["accessors"][key]["count"] // 3
    return total


def read_glb(path: str | Path, weld: float = 1e-6) -> Mesh:
    """Every triangle in the scene, in world space, welded at `weld`."""
    data = Path(path).read_bytes()
    if len(data) < 12:
        raise ValueError(f"{path}: too short to be a GLB")
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"{path}: not a GLB (magic {magic!r})")
    if version != 2:
        raise ValueError(f"{path}: GLB version {version}, only 2 is supported")
    if length > len(data):
        raise ValueError(f"{path}: header claims {length} bytes, file has {len(data)}")

    gltf, binary = _chunks(data, length)
    positions, indices = _walk(gltf, binary)

    # Weld: glTF splits vertices wherever a UV or normal seam falls, so the same
    # corner can appear a dozen times. Measuring topology on the unwelded stream
    # would report a watertight model as millions of boundary edges.
    key: dict[tuple[float, float, float], int] = {}
    vertices: list[Vec3] = []
    remap: list[int] = []
    for p in positions:
        k = (round(p[0] / weld), round(p[1] / weld), round(p[2] / weld))
        index = key.get(k)
        if index is None:
            index = len(vertices)
            key[k] = index
            vertices.append(p)
        remap.append(index)

    faces: list[tuple[int, ...]] = []
    for i in range(0, len(indices) - 2, 3):
        face = (remap[indices[i]], remap[indices[i + 1]], remap[indices[i + 2]])
        if len(set(face)) != 3:
            continue  # degenerate after welding: duplicate corner
        faces.append(face)
    if not faces:
        raise ValueError(f"{path}: no TRIANGLES primitives")
    return Mesh(vertices=vertices, faces=faces, source=str(path))


def _chunks(data: bytes, length: int) -> tuple[dict, bytes]:
    gltf, binary = {}, b""
    offset = 12
    while offset + 8 <= length:
        size, kind = struct.unpack_from("<II", data, offset)
        payload = data[offset + 8 : offset + 8 + size]
        if kind == _JSON_CHUNK:
            gltf = json.loads(payload.decode("utf-8"))
        elif kind == _BIN_CHUNK:
            binary = payload
        offset += 8 + size
    if not gltf:
        raise ValueError("GLB has no JSON chunk")
    return gltf, binary


def _accessor(gltf: dict, binary: bytes, index: int) -> list[tuple]:
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    fmt, size = _COMPONENT[accessor["componentType"]]
    width = _WIDTH[accessor["type"]]
    base = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride") or size * width
    return [struct.unpack_from("<" + fmt * width, binary, base + i * stride) for i in range(accessor["count"])]


def _matrix(node: dict) -> list[list[float]] | None:
    if "matrix" in node:
        m = node["matrix"]
        return [[m[0], m[4], m[8], m[12]], [m[1], m[5], m[9], m[13]],
                [m[2], m[6], m[10], m[14]], [m[3], m[7], m[11], m[15]]]
    if not any(k in node for k in ("translation", "rotation", "scale")):
        return None
    tx, ty, tz = node.get("translation", [0.0, 0.0, 0.0])
    qx, qy, qz, qw = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    sx, sy, sz = node.get("scale", [1.0, 1.0, 1.0])
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz, wx, wy, wz = qx * qy, qx * qz, qy * qz, qw * qx, qw * qy, qw * qz
    rotation = [
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ]
    scale = (sx, sy, sz)
    return [[rotation[i][j] * scale[j] for j in range(3)] + [(tx, ty, tz)[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


def _compose(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _apply(m: list[list[float]], p: Vec3) -> Vec3:
    return (
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    )


def _walk(gltf: dict, binary: bytes) -> tuple[list[Vec3], list[int]]:
    """Flatten the scene graph into one position list and one triangle index list."""
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    roots = scenes[gltf.get("scene", 0)]["nodes"] if scenes else range(len(nodes))
    positions: list[Vec3] = []
    indices: list[int] = []
    identity = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]

    def visit(index: int, parent: list[list[float]]) -> None:
        node = nodes[index]
        local = _matrix(node)
        world = _compose(parent, local) if local else parent
        if "mesh" in node:
            for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
                if primitive.get("mode", 4) != 4:
                    continue
                start = len(positions)
                for p in _accessor(gltf, binary, primitive["attributes"]["POSITION"]):
                    positions.append(_apply(world, (p[0], p[1], p[2])))
                if "indices" in primitive:
                    for (i,) in _accessor(gltf, binary, primitive["indices"]):
                        indices.append(start + i)
                else:
                    indices.extend(range(start, len(positions)))
        for child in node.get("children", []):
            visit(child, world)

    for root in roots:
        visit(root, identity)
    return positions, indices
