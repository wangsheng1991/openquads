"""openquads — measure quad-mesh assets, and compare them against a commercial baseline."""

from __future__ import annotations

__version__ = "0.1.0"

from .mesh import Mesh, read_mesh, write_mesh  # noqa: E402
from .score import assess  # noqa: E402

__all__ = ["Mesh", "read_mesh", "write_mesh", "assess", "__version__"]
