"""The learned linker: a small MLP over the five pair features.

This module imports torch lazily, so the package still installs and the whole
non-learned pipeline still tests on a machine without a GPU or a torch wheel.
It is not covered by the test suite; its numbered results — and the reason it
loses to the geometric solver — are in docs/G2-DECODER.md. Those numbers came
from torch 2.2.2 on Python 3.9.6, CPU, because that is the newest wheel that
exists for Intel macOS.

The model is intentionally small: about 4.6k parameters. G2 asks whether the
anchor representation carries enough information, and a tiny model answers that
question honestly; a large one would hide a representation failure behind
capacity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from .anchors import Anchors
from .features import FEATURE_NAMES

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .dataset import Example

HIDDEN = 64
DEFAULT_EPOCHS = 40
DEFAULT_LR = 1e-2


def _require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as error:  # pragma: no cover - depends on the machine
        raise ImportError(
            "torch is required for the learned linker; install it with "
            "`pip install torch`, or run `scripts/train_linker.py --baseline-only` "
            "to reproduce the geometric baselines without it."
        ) from error
    import torch

    return torch


def build_model(feature_count: int = len(FEATURE_NAMES), hidden: int = HIDDEN):
    """A 5 → 64 → 64 → 1 scorer."""
    torch = _require_torch()
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(feature_count, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, 1),
    )


@dataclass
class TrainingReport:
    epochs: int
    examples: int
    parameters: int
    loss_first: float
    loss_last: float
    positives: int


def _flatten(examples: Sequence["Example"]):
    torch = _require_torch()
    rows: list[list[float]] = []
    labels: list[float] = []
    for example in examples:
        for row, label in zip(example.features, example.labels):
            rows.append(list(row))
            labels.append(float(label))
    if not rows:
        raise ValueError("no training rows: build examples from a non-empty corpus")
    return torch.tensor(rows, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)


def train(
    examples: Sequence["Example"],
    *,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    batch_size: int = 4096,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[object, TrainingReport]:
    """Pointwise BCE over shortlisted candidates; returns (model, report).

    Pointwise rather than a per-face ranking loss: the downstream assembly step
    already rejects impossible faces, so the scorer's job is calibration, and BCE
    is the cheapest way to get there.
    """
    torch = _require_torch()
    import torch.nn as nn

    torch.manual_seed(seed)
    model = build_model().to(device)
    inputs, targets = _flatten(examples)
    inputs = inputs.to(device)
    targets = targets.to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    history: list[float] = []
    for _ in range(epochs):
        permutation = torch.randperm(inputs.shape[0], device=device)
        total = 0.0
        batches = 0
        for start in range(0, inputs.shape[0], batch_size):
            index = permutation[start : start + batch_size]
            optimiser.zero_grad()
            logits = model(inputs[index]).squeeze(-1)
            loss = loss_fn(logits, targets[index])
            loss.backward()
            optimiser.step()
            total += float(loss.detach())
            batches += 1
        history.append(total / max(1, batches))

    report = TrainingReport(
        epochs=epochs,
        examples=len(examples),
        parameters=sum(p.numel() for p in model.parameters()),
        loss_first=round(history[0], 5),
        loss_last=round(history[-1], 5),
        positives=int(targets.sum().item()),
    )
    return model, report


class TorchScorer:
    """A trained model behind the plain `Scorer` callable the linkers expect."""

    def __init__(self, model, device: str = "cpu") -> None:
        self._model = model
        self._device = device

    def __call__(self, rows: Sequence[Sequence[float]]) -> list[float]:
        torch = _require_torch()
        with torch.no_grad():
            inputs = torch.tensor([list(row) for row in rows], dtype=torch.float32)
            logits = self._model(inputs.to(self._device)).squeeze(-1)
            return torch.sigmoid(logits).tolist()


def save(model, path: str) -> None:
    torch = _require_torch()
    torch.save(model.state_dict(), path)


def load(path: str, feature_count: int = len(FEATURE_NAMES), hidden: int = HIDDEN, device: str = "cpu"):
    torch = _require_torch()
    model = build_model(feature_count=feature_count, hidden=hidden).to(device)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def linker(
    model, *, width: int = 12, k: int = 4, device: str = "cpu", surface: bool = False
):
    """A harness-compatible linker that scores shortlists with the model.

    `surface=True` scores the normal-filtered shortlist instead of the distance
    one. The model trains on whatever shortlist it is evaluated on, so both
    variants are separate experiments, not one model and two evaluations.
    """
    from . import linkers

    scorer = TorchScorer(model, device=device)

    def learned(anchors: Anchors) -> list[list[int]]:
        return linkers.link_with_scorer(anchors, scorer, k=k, width=width, surface=surface)

    learned.__name__ = "torch_linker" + ("_surface" if surface else "")
    return learned
