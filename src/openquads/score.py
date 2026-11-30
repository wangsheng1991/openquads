"""The scorecard: four pillars, explicit formulas, no hidden weights.

A single number invites over-claiming, so every pillar is also reported on its
own and each formula is one readable line of arithmetic. The weights are a
benchmark convention (docs/BENCHMARK.md), not a claim about physical quality; a
report that quotes the composite must quote the pillars beside it.

What each pillar is trying to capture:

topology    is this a quad mesh a pipeline can consume — quads, consistent
            winding, no non-manifold edges.
geometry    are the quads actually flat and non-degenerate, so they shade.
editability can the artist grab a ring and pull it — strips that close, and
            regular valence instead of a field of poles.
texture     did the UV atlas get used, at an even texel density.

Editability is deliberately multiplicative in two halves: a layout with perfect
strips but a pole at every vertex is not editable, and neither is a regular grid
where nothing closes into a ring. Both halves are scored 0-1 and the weaker one
dominates, which is the behaviour an artist would recognise.
"""

from __future__ import annotations

from . import loops, metrics, uv
from .mesh import Mesh

WEIGHTS = {
    "topology": 0.35,
    "geometry": 0.30,
    "editability": 0.25,
    "texture": 0.10,
}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def valence_quality(measurement: dict) -> float:
    """1.0 when every vertex has the regular valence for a quad mesh.

    Regular means valence 4 inside the surface and 2-3 on an open border, so a
    cube's eight corners are one third of its vertices and count as irregular —
    which is the honest reading, not a bug in the fixture.
    """
    ratios = measurement["ratios"]
    interior = 1.0 - _clamp01(ratios["irregular_interior_ratio"])
    if measurement["vertices"]["boundary"]:
        boundary = 1.0 - _clamp01(ratios["irregular_boundary_ratio"])
        return 0.75 * interior + 0.25 * boundary
    return interior


def strip_quality(strip_stats: dict) -> float:
    closed = _clamp01(strip_stats["strip_closed_ratio"])
    coverage = _clamp01(strip_stats["strip_face_coverage"])
    return 0.5 * closed + 0.5 * coverage


def pillars(measurement: dict, strip_stats: dict, uv_stats: dict) -> dict[str, float]:
    ratios = measurement["ratios"]
    counts = measurement["counts"]

    nonmanifold_pressure = _clamp01(
        (counts["nonmanifold_edges"] / max(1, counts["edges"])) * 10.0
    )
    topology = (
        100.0
        * _clamp01(ratios["quad_ratio"])
        * _clamp01(ratios["winding_consistency"])
        * (1.0 - nonmanifold_pressure)
    )

    geometry = (
        100.0
        * (1.0 - _clamp01(ratios["nonplanar_quad_ratio"]))
        * (1.0 - _clamp01(ratios["degenerate_ratio"]))
    )

    editability = (
        100.0
        * strip_quality(strip_stats)
        * (0.5 + 0.5 * valence_quality(measurement))
    )

    if uv_stats["present"]:
        texture = (
            100.0
            * _clamp01(uv_stats["coverage"])
            * (1.0 - _clamp01(uv_stats["texel_density_cv"]))
            * (1.0 - _clamp01(uv_stats["out_of_range_ratio"]))
        )
    else:
        texture = 0.0

    return {
        "topology": round(topology, 1),
        "geometry": round(geometry, 1),
        "editability": round(editability, 1),
        "texture": round(texture, 1),
    }


def composite(pillar_scores: dict[str, float]) -> float:
    total = sum(pillar_scores[name] * weight for name, weight in WEIGHTS.items())
    return round(total, 1)


def assess(mesh: Mesh) -> dict:
    """Measure one mesh and return the full scorecard record."""
    measurement = metrics.measure(mesh)
    strip_stats = loops.summarise(mesh)
    uv_stats = uv.measure(mesh)
    pillar_scores = pillars(measurement, strip_stats, uv_stats)
    return {
        "source": mesh.source,
        "faces": measurement["counts"]["faces"],
        "quads": measurement["counts"]["quads"],
        "score": {"composite": composite(pillar_scores), **pillar_scores},
        "measurements": measurement,
        "strips": strip_stats,
        "uv": uv_stats,
        "weights": dict(WEIGHTS),
    }


def delta(ours: dict, baseline: dict) -> dict:
    """Per-pillar difference, ours minus baseline, in points."""
    keys = ["composite", *WEIGHTS]
    return {key: round(ours["score"][key] - baseline["score"][key], 1) for key in keys}
