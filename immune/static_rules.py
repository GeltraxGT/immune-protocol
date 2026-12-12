"""Static-rule baseline detector (simulation).

The control group.  A static signature is a set of fixed axis-aligned
boxes learned once -- from the *initial* strain only -- and never updated:
no memory, no vaccination, no adaptation.  It exposes the same
``inspect(point) -> bool`` interface as :class:`immune.node.Node` so the
benchmark can run both under identical, evolving attacks and attribute
the difference to adaptation rather than to the harness.

Expected behaviour, stated up front so the benchmark is a test of it and
not a surprise: static rules do well while the strain stays where the
signature was learned, then decay as the strain drifts out of the box,
and they never recognise a different strain at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .detectors import Point, validate_point as _validate_point


@dataclass(frozen=True)
class Box:
    """An axis-aligned box: ``low[i] <= point[i] <= high[i]`` for all i."""

    low: Point
    high: Point

    def __post_init__(self) -> None:
        low = _validate_point(self.low, name="low")
        high = _validate_point(self.high, name="high")
        if len(low) != len(high):
            raise ValueError(f"box dimension mismatch: {len(low)} != {len(high)}")
        if any(lo > hi for lo, hi in zip(low, high)):
            raise ValueError(f"box low must be <= high per dimension, got {low} / {high}")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    @property
    def dim(self) -> int:
        return len(self.low)

    def contains(self, point: Iterable[float]) -> bool:
        p = _validate_point(point)
        if len(p) != self.dim:
            raise ValueError(
                f"dimension mismatch: box is {self.dim}-d, point is {len(p)}-d"
            )
        return all(lo <= x <= hi for lo, x, hi in zip(self.low, p, self.high))


class StaticRules:
    """Fixed-box signature detector with the Node inspect interface."""

    def __init__(self, boxes: Iterable[Box]) -> None:
        self._boxes: tuple[Box, ...] = tuple(boxes)
        for box in self._boxes:
            if not isinstance(box, Box):
                raise TypeError(f"boxes must be Box objects, got {type(box).__name__}")
        if self._boxes and any(b.dim != self._boxes[0].dim for b in self._boxes):
            raise ValueError("all boxes must have the same dimension")

    # -- construction -------------------------------------------------------

    @classmethod
    def from_initial_strain(
        cls, points: Iterable[Iterable[float]], margin: float = 0.05
    ) -> "StaticRules":
        """Learn one bounding box from initial-strain points, plus ``margin``.

        This is the only learning a static signature ever does.  The box
        is the per-dimension min/max of ``points`` expanded by ``margin``
        on every side (not clipped to [0, 1]: a signature may legitimately
        extend past the feature bounds).
        """
        pts = [_validate_point(p, name="initial strain point") for p in points]
        if not pts:
            raise ValueError("cannot learn static rules from zero points")
        dim = len(pts[0])
        if any(len(p) != dim for p in pts):
            raise ValueError("all points must have the same dimension")
        margin = float(margin)
        if not math.isfinite(margin) or margin < 0:
            raise ValueError(f"margin must be a finite number >= 0, got {margin!r}")
        low = tuple(min(p[i] for p in pts) - margin for i in range(dim))
        high = tuple(max(p[i] for p in pts) + margin for i in range(dim))
        return cls([Box(low=low, high=high)])

    # Aliases: the same one-shot learning under other natural names.
    from_points = from_initial_strain
    learn_from = from_initial_strain

    # -- inspection (same interface as Node) --------------------------------

    @property
    def boxes(self) -> tuple[Box, ...]:
        return self._boxes

    @property
    def memory_cells(self) -> tuple:
        """Static rules hold no memory; present for interface parity."""
        return ()

    def explain(self, point: Iterable[float]) -> str | None:
        """``"static"`` if a box contains ``point``, else None."""
        p = _validate_point(point)
        return "static" if any(box.contains(p) for box in self._boxes) else None

    def inspect(self, point: Iterable[float]) -> bool:
        """Return True iff ``point`` falls inside any fixed box."""
        return self.explain(point) is not None

    # -- the point of the baseline: it does not adapt ------------------------

    def learn(self, attack_point: Iterable[float]) -> bool:
        """No-op: static rules never update.  Always returns False."""
        return False

    def vaccinate(self, memory_cells: Iterable) -> int:
        """No-op: static rules accept no shared memory.  Always returns 0."""
        return 0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"StaticRules(boxes={len(self._boxes)})"


#: Aliases for the baseline under other natural names.
StaticRuleDetector = StaticRules
StaticBaseline = StaticRules
