"""G2 experiment: recover quad connectivity from anchors.

The pieces, in the order data flows:

``synth``      procedural quad assets, one per failure mode
``anchors``    vertices + face centroids (+ normals), the decoder's whole input
``features``   five scale-normalised numbers per (centroid, point) pair
``linkers``    nearest-point baseline and any scorer plugged into the same shape
``assemble``   candidate faces → validated, oriented mesh, rejections counted
``harness``    per-category recall / exactness / editability of a linker
``dataset``    training examples, plain Python, testable without a GPU
``torch_linker`` the learned scorer (imports torch lazily; not needed for tests)
"""

from __future__ import annotations

from .anchors import Anchors, extract, perturb, shuffled_copy
from .assemble import Assembly, assemble, order_cycle
from .harness import evaluate, to_markdown
from .linkers import link_with_scorer, nearest, solver, surface_shortlist
from .synth import CATEGORIES, SyntheticAsset, corpus

__all__ = [
    "Anchors",
    "Assembly",
    "CATEGORIES",
    "SyntheticAsset",
    "assemble",
    "corpus",
    "evaluate",
    "extract",
    "link_with_scorer",
    "nearest",
    "solver",
    "surface_shortlist",
    "order_cycle",
    "perturb",
    "shuffled_copy",
    "to_markdown",
]
