"""The G2 harness: run a linker over a corpus and report where it breaks.

Two numbers decide the gate. `face_recall` says how much of the surface the
linker recovered; `exact` says whether an asset came out whole. The second one is
the honest one — an artist does not care about 97% of faces if the last three
left a hole.

Results are always broken down by category, because a mean hides exactly the
failure the experiment exists to find: thin shells and close parts collapsing
while flat boxes look perfect.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .. import score as scorecard
from ..mesh import Mesh
from . import linkers
from .anchors import extract, perturb, shuffled_copy
from .assemble import assemble


@dataclass(frozen=True)
class AssetResult:
    name: str
    category: str
    truth_faces: int
    built_faces: int
    matched: int
    exact: bool
    acceptance: float
    winding_conflicts: int
    composite: float | None
    rejected: dict[str, int]
    # The assembled mesh, only when the caller asked to keep it: scoring a rebuild
    # is what turns "97% of faces came back" into a number a reader can compare.
    mesh: Mesh | None = None


def _compare(predicted, truth) -> tuple[int, int, int]:
    pred_sets = [frozenset(face) for face in predicted]
    true_sets = [frozenset(face) for face in truth]
    remaining = list(pred_sets)
    matched = 0
    for face in true_sets:
        if face in remaining:
            remaining.remove(face)
            matched += 1
    return matched, len(remaining), len(true_sets)


def evaluate_asset(
    asset,
    linker,
    *,
    seed: int = 0,
    sigma: float = 0.0,
    spurious: int = 0,
    with_score: bool = True,
    with_mesh: bool = False,
    noise_target: str = "both",
) -> AssetResult:
    rng = random.Random(seed)
    anchors = extract(asset.mesh, category=asset.category, name=asset.name)
    anchors = shuffled_copy(anchors, rng)
    if sigma or spurious:
        anchors = perturb(anchors, rng, sigma=sigma, spurious=spurious, target=noise_target)
    candidates = linker(anchors)
    assembly = assemble(list(anchors.points), candidates)
    matched, extras, truth_count = _compare(assembly.mesh.faces, anchors.truth)
    exact = matched == truth_count and extras == 0
    composite = scorecard.assess(assembly.mesh)["score"]["composite"] if with_score else None
    return AssetResult(
        name=asset.name,
        category=asset.category,
        truth_faces=truth_count,
        built_faces=assembly.built,
        matched=matched,
        exact=exact,
        acceptance=assembly.acceptance,
        winding_conflicts=assembly.winding_conflicts,
        composite=composite,
        rejected=assembly.rejected,
        mesh=assembly.mesh if with_mesh else None,
    )


def evaluate(
    assets,
    linker,
    *,
    seed: int = 0,
    sigma: float = 0.0,
    spurious: int = 0,
    with_score: bool = True,
) -> dict:
    """Score one linker over a corpus, overall and per category."""
    results = [
        evaluate_asset(
            asset,
            linker,
            seed=seed,
            sigma=sigma,
            spurious=spurious,
            with_score=with_score,
        )
        for asset in assets
    ]
    return {
        "linker": getattr(linker, "__name__", "linker"),
        "sigma": sigma,
        "spurious": spurious,
        "assets": results,
        "overall": _aggregate(results),
        "by_category": {
            category: _aggregate([r for r in results if r.category == category])
            for category in sorted({r.category for r in results})
        },
    }


def _aggregate(results: list[AssetResult]) -> dict:
    if not results:
        return {"assets": 0}
    truth = sum(r.truth_faces for r in results)
    matched = sum(r.matched for r in results)
    built = sum(r.built_faces for r in results)
    composites = [r.composite for r in results if r.composite is not None]
    return {
        "assets": len(results),
        "face_recall": round(matched / truth, 4) if truth else 0.0,
        "face_precision": round(matched / built, 4) if built else 0.0,
        "exact_assets": sum(1 for r in results if r.exact),
        "exact_rate": round(sum(1 for r in results if r.exact) / len(results), 4),
        "acceptance": round(sum(r.acceptance for r in results) / len(results), 4),
        "winding_conflicts": sum(r.winding_conflicts for r in results),
        "composite": round(sum(composites) / len(composites), 1) if composites else None,
    }


def to_markdown(result: dict, baseline: dict | None = None) -> str:
    """One table per corpus; a baseline column when two runs are compared."""
    lines = [
        f"# G2 link probe — {result['linker']}"
        + (f" vs {baseline['linker']}" if baseline else ""),
        "",
        f"Noise sigma {result['sigma']}, spurious points {result['spurious']}.",
        "",
    ]
    header = "| category | assets | face recall | precision | exact rate | acceptance | composite |"
    rule = "| --- | --- | --- | --- | --- | --- | --- |"
    lines += [header, rule]
    rows = [("**all**", result["overall"])] + list(result["by_category"].items())
    for label, stats in rows:
        if not stats.get("assets"):
            continue
        lines.append(
            f"| {label} | {stats['assets']} | {stats['face_recall']:.3f} | "
            f"{stats['face_precision']:.3f} | {stats['exact_rate']:.2f} | "
            f"{stats['acceptance']:.2f} | {stats['composite'] if stats['composite'] is not None else '—'} |"
        )
    if baseline:
        lines += ["", "## Delta against the baseline (ours − baseline)", "", "| category | face recall | exact rate | composite |", "| --- | --- | --- | --- |"]
        labels = ["all"] + list(result["by_category"])
        for label in labels:
            ours = result["overall"] if label == "all" else result["by_category"][label]
            base = baseline["overall"] if label == "all" else baseline["by_category"].get(label, {})
            if not base.get("assets"):
                continue
            lines.append(
                f"| {label} | {ours['face_recall'] - base['face_recall']:+.3f} | "
                f"{ours['exact_rate'] - base['exact_rate']:+.2f} | "
                f"{(ours['composite'] or 0) - (base['composite'] or 0):+.1f} |"
            )
    lines += [
        "",
        "_face recall counts exact face matches (same vertex set); exact rate counts assets "
        "that came out whole. Both come from ground-truth topology that only the synthetic "
        "corpus has._",
    ]
    return "\n".join(lines) + "\n"


def nearest_linker(anchors):
    """The distance baseline, exposed as a linker callable for the harness."""
    return linkers.nearest(anchors)


def solver_linker(anchors):
    """The surface-aware subset solver, exposed as a linker callable."""
    return linkers.solver(anchors)
