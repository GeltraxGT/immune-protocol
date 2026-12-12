"""A network node with antibody detectors and memory cells (simulation).

Inspection order matters and mirrors immunology:

1. **Memory first.**  Memory cells are detectors centred on confirmed
   attack points this node has seen (or been vaccinated with).  They are
   checked first: a recognised attack is flagged immediately, without
   consulting the broader detector repertoire.
2. **Detectors second.**  The negative-selection repertoire catches
   points unlike self, including attacks never seen before.

Learning and vaccination:

* :meth:`Node.learn` turns a confirmed attack point into a memory cell
  (secondary response: the same attack is caught faster / more reliably
  next time, and nearby variants within the memory radius too).
* :meth:`Node.vaccinate` merges memory cells shared by another node, so
  immunity spreads through the network without every node having to be
  attacked first.

Honest limit: memory is indiscriminate.  Learning a point near self
traffic creates an autoimmune memory cell that will flag legitimate
traffic; nothing here verifies that a learned point really was hostile.
"""

from __future__ import annotations

from typing import Hashable, Iterable, Union

from .detectors import Detector, _matches_validated, validate_point

#: Radius of a memory cell created by :meth:`Node.learn`.  Slightly wider
#: than a typical detector: memory should also catch close variants of a
#: known attack (the strain will have drifted a little since it was seen).
DEFAULT_MEMORY_RADIUS = 0.20

# A memory cell may be supplied either as a Detector or as a bare point
# (wrapped in a Detector with the default memory radius).
MemoryCellLike = Union[Detector, Iterable[float]]


def _as_detector(cell: MemoryCellLike, radius: float = DEFAULT_MEMORY_RADIUS) -> Detector:
    if isinstance(cell, Detector):
        return cell
    return Detector(center=tuple(cell), radius=radius)  # type: ignore[arg-type]


class Node:
    """One simulated network node.

    Args:
        node_id: any hashable identifier, kept verbatim.
        detectors: the negative-selection repertoire (see
            :func:`immune.detectors.generate_detectors`).
        memory: optional initial memory cells (``Detector`` objects or
            bare attack points).
        memory_radius: radius given to memory cells created by
            :meth:`learn` and to bare points passed as memory.
    """

    def __init__(
        self,
        node_id: Hashable,
        detectors: Iterable[Detector],
        memory: Iterable[MemoryCellLike] | None = None,
        *,
        memory_radius: float = DEFAULT_MEMORY_RADIUS,
    ) -> None:
        self.node_id = node_id
        self._detectors: tuple[Detector, ...] = tuple(detectors)
        for d in self._detectors:
            if not isinstance(d, Detector):
                raise TypeError(f"detectors must be Detector objects, got {type(d).__name__}")
        # Validate the radius eagerly even if nothing is ever learned.
        Detector(center=(0.0,), radius=memory_radius)
        self._memory_radius = float(memory_radius)
        self._memory: list[Detector] = []
        if memory is not None:
            self.vaccinate(memory)

    # -- introspection ----------------------------------------------------

    @property
    def detectors(self) -> tuple[Detector, ...]:
        """The detector repertoire, as an immutable snapshot."""
        return self._detectors

    @property
    def memory_cells(self) -> tuple[Detector, ...]:
        """Current memory cells, as an immutable snapshot.

        Pass this straight to another node's :meth:`vaccinate` to share
        immunity.
        """
        return tuple(self._memory)

    @property
    def memory_radius(self) -> float:
        return self._memory_radius

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Node({self.node_id!r}, detectors={len(self._detectors)}, "
            f"memory={len(self._memory)})"
        )

    # -- inspection ---------------------------------------------------------

    def explain(self, point: Iterable[float]) -> str | None:
        """Why ``point`` would be flagged: ``"memory"``, ``"detector"``, or None.

        Memory is checked first, so a point matched by both reports
        ``"memory"``.
        """
        p = validate_point(point)
        if any(_matches_validated(cell, p) for cell in self._memory):
            return "memory"
        if any(_matches_validated(d, p) for d in self._detectors):
            return "detector"
        return None

    def inspect(self, point: Iterable[float]) -> bool:
        """Return True iff ``point`` is flagged (memory checked first)."""
        return self.explain(point) is not None

    # -- learning / vaccination --------------------------------------------

    def learn(self, attack_point: Iterable[float]) -> bool:
        """Add a memory cell for a confirmed attack point.

        Returns True if a cell was added, False if existing memory already
        covers the point (no duplicate is stored).  Note the autoimmune
        risk in the module docstring: the caller vouches that this point
        really was hostile.
        """
        p = validate_point(attack_point, name="attack_point")
        if any(_matches_validated(cell, p) for cell in self._memory):
            return False
        self._memory.append(Detector(center=p, radius=self._memory_radius))
        return True

    def vaccinate(self, memory_cells: Iterable[MemoryCellLike]) -> int:
        """Merge shared memory cells into this node; return how many were added.

        Cells already present (same centre and radius) are skipped, so
        vaccinating twice with the same cells is a no-op the second time.
        Unlike :meth:`learn`, coverage does not suppress a cell: shared
        memory is merged verbatim, exactly as the donor held it.
        """
        added = 0
        existing = set(self._memory)
        for cell in memory_cells:
            detector = _as_detector(cell, self._memory_radius)
            if detector in existing:
                continue
            self._memory.append(detector)
            existing.add(detector)
            added += 1
        return added
