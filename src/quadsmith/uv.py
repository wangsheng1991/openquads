"""UV atlas measurements: how much of the texture the asset actually earns.

Two failures are common in generated 3D and both are invisible in a render
turntable: an atlas that is 30% empty (so the texture budget was spent on
nothing), and wildly uneven texel density (so one part is crisp and the next is
mush). Both are computable from the UV layout alone.
"""

from __future__ import annotations

from math import sqrt

from .mesh import Mesh

GRID = 64  # coverage probe resolution; coarse is enough and keeps this O(cells)


def _tri_area(p, q, r) -> float:
    return abs((q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1])) / 2.0


def _point_in_triangle(p, a, b, c) -> bool:
    d1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    d2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
    d3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def _face_3d_area(face: tuple[int, ...], vertices) -> float:
    # Fan triangulation is enough for an area proxy on the convex faces we score.
    total = 0.0
    a = vertices[face[0]]
    for i in range(1, len(face) - 1):
        b = vertices[face[i]]
        c = vertices[face[i + 1]]
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        total += 0.5 * sqrt(cx * cx + cy * cy + cz * cz)
    return total


def measure(mesh: Mesh) -> dict:
    """UV coverage, texel-density spread and out-of-range percentage."""
    if not mesh.has_uvs:
        return {
            "present": False,
            "coverage": 0.0,
            "texel_density_cv": 0.0,
            "out_of_range_ratio": 0.0,
            "collapsed_ratio": 0.0,
        }

    covered = [[False] * GRID for _ in range(GRID)]
    densities: list[float] = []
    out_of_range = 0
    collapsed = 0

    for face, face_uv in zip(mesh.faces, mesh.face_uvs):
        poly = [mesh.uvs[i] for i in face_uv]
        if any(u < -1e-6 or u > 1 + 1e-6 or v < -1e-6 or v > 1 + 1e-6 for u, v in poly):
            out_of_range += 1
        uv_area = 0.0
        for i in range(1, len(poly) - 1):
            tri = (poly[0], poly[i], poly[i + 1])
            uv_area += _tri_area(*tri)
            if _tri_area(*tri) <= 1e-12:
                continue  # a collapsed triangle covers no cells, and point-in-triangle would lie
            xs = [p[0] for p in tri]
            ys = [p[1] for p in tri]
            x0 = max(0, int(min(xs) * GRID) - 1)
            x1 = min(GRID - 1, int(max(xs) * GRID) + 1)
            y0 = max(0, int(min(ys) * GRID) - 1)
            y1 = min(GRID - 1, int(max(ys) * GRID) + 1)
            for gx in range(x0, x1 + 1):
                for gy in range(y0, y1 + 1):
                    if covered[gy][gx]:
                        continue
                    px = (gx + 0.5) / GRID
                    py = (gy + 0.5) / GRID
                    if _point_in_triangle((px, py), *tri):
                        covered[gy][gx] = True
        area_3d = _face_3d_area(face, mesh.vertices)
        if uv_area <= 1e-12:
            collapsed += 1
        elif area_3d > 1e-12:
            densities.append(sqrt(area_3d / uv_area))  # texels per unit length proxy

    filled = sum(1 for row in covered for cell in row if cell)
    mean = sum(densities) / len(densities) if densities else 0.0
    if mean:
        variance = sum((d - mean) ** 2 for d in densities) / len(densities)
        cv = sqrt(variance) / mean
    else:
        cv = 0.0

    return {
        "present": True,
        "coverage": filled / (GRID * GRID),
        "texel_density_cv": cv,
        "out_of_range_ratio": out_of_range / len(mesh.faces) if mesh.faces else 0.0,
        "collapsed_ratio": collapsed / len(mesh.faces) if mesh.faces else 0.0,
    }
