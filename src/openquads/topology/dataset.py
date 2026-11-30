"""Training examples, in plain Python so the data path is testable without a GPU.

One example is a centroid's shortlist: a small matrix of pair features and a
label per candidate saying "this point is one of the corners of that centroid's
face". The label comes from ground truth that exists only in this experiment; at
inference time the model sees the same features and nothing else.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .anchors import Anchors, extract, perturb, shuffled_copy
from .features import pair_features, shortlist


@dataclass(frozen=True)
class Example:
    features: tuple[tuple[float, ...], ...]
    labels: tuple[float, ...]
    centroid: int

    @property
    def positive_count(self) -> int:
        return sum(1 for label in self.labels if label > 0.5)


def examples_for(anchors: Anchors, width: int = 12, surface: bool = False) -> list[Example]:
    """Build one example per centroid from perfect anchors.

    `surface=True` takes the normal-filtered shortlist. Training and evaluation
    must agree on this: a model trained on distance shortlists has never seen a
    far corner, and will score one badly if it is handed one.
    """
    from .linkers import surface_shortlist

    truth = {index: set(face) for index, face in enumerate(anchors.truth)}
    out: list[Example] = []
    for ci in range(len(anchors.centroids)):
        neighbours = (
            surface_shortlist(anchors, ci, width)
            if surface
            else shortlist(anchors, ci, width)
        )
        if not neighbours:
            continue
        rows = tuple(pair_features(anchors, ci, index, neighbours) for index, _ in neighbours)
        corner_set = truth.get(ci, set())
        labels = tuple(1.0 if index in corner_set else 0.0 for index, _ in neighbours)
        out.append(Example(features=rows, labels=labels, centroid=ci))
    return out


def build(
    assets,
    *,
    width: int = 12,
    sigma: float = 0.0,
    spurious: int = 0,
    seed: int = 0,
    surface: bool = False,
) -> list[Example]:
    """Examples for a corpus, optionally with the perturbations of stage 2b."""
    rng = random.Random(seed)
    out: list[Example] = []
    for asset in assets:
        anchors = extract(asset.mesh, category=asset.category, name=asset.name)
        anchors = shuffled_copy(anchors, rng)
        if sigma or spurious:
            anchors = perturb(anchors, rng, sigma=sigma, spurious=spurious)
        out.extend(examples_for(anchors, width=width, surface=surface))
    return out
