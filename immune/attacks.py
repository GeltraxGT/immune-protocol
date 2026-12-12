"""Simulated traffic generators: self traffic and mutating attack strains.

Everything here is a *simulation*.  Points live in the unit hypercube
``[0, 1]^d`` (``d = 4`` by default) and stand in for normalised traffic
features; they are not captures of real network traffic.

* Self traffic is a tight Gaussian cluster (legitimate behaviour is
  comparatively regular).
* Each attack strain is a Gaussian cluster elsewhere in the space whose
  centre *drifts* with time (``tick``): the strain mutates, so a signature
  learned at tick 0 progressively stops matching it.  Drift reflects off
  the walls of the hypercube instead of pinning to them, so a strain keeps
  moving on long horizons rather than freezing in a corner.
* An integer ``strain`` selects a *generation* of the primary lineage
  (``alpha``): generation ``g`` is alpha after ``g * GENERATION_TICKS``
  ticks of drift.  Generation 0 is the initial strain; a large generation
  index is a far-mutated descendant -- effectively a new strain.  Named
  strains (``"beta"`` etc.) are distinct lineages at their own centres.

All randomness flows through the caller's ``rng``; there is no global RNG
state, so every generator is deterministic given its seed.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Union

from .detectors import Point

DEFAULT_DIM = 4

#: Centre / spread of legitimate ("self") traffic in 4-d.
SELF_CENTER: Point = (0.35, 0.35, 0.35, 0.35)
SELF_SPREAD = 0.06

#: Default per-dimension standard deviation of an attack cluster.
ATTACK_SPREAD = 0.05


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _reflect01(value: float) -> float:
    """Fold ``value`` into [0, 1] by reflection (triangle wave)."""
    folded = value % 2.0
    return folded if folded <= 1.0 else 2.0 - folded


def _extend(center: Point, dim: int) -> Point:
    """Adapt a 4-d centre to ``dim`` dimensions deterministically."""
    if dim == len(center):
        return center
    if dim < len(center):
        return center[:dim]
    # Extra dimensions cycle through the known coordinates, nudged so the
    # point does not sit on a diagonal of repeated values.
    extra = tuple(
        _clip01(center[i % len(center)] + 0.05 * ((i // len(center)) + 1))
        for i in range(dim - len(center))
    )
    return center + extra


@dataclass(frozen=True)
class Strain:
    """One simulated attack strain: a drifting Gaussian cluster.

    ``drift`` is the per-tick movement of the centre (mutation).  At tick
    ``t`` the centre is ``center + drift * t`` reflected into ``[0, 1]^d``.
    """

    name: str
    center: Point
    drift: Point
    spread: float = ATTACK_SPREAD

    def __post_init__(self) -> None:
        center = tuple(float(c) for c in self.center)
        drift = tuple(float(c) for c in self.drift)
        if not center or len(center) != len(drift):
            raise ValueError("center and drift must be non-empty and equally sized")
        if not all(math.isfinite(c) for c in center + drift):
            raise ValueError("center and drift coordinates must be finite")
        if not all(0.0 <= c <= 1.0 for c in center):
            raise ValueError(f"strain center must lie in [0, 1]^d, got {center!r}")
        spread = float(self.spread)
        if not math.isfinite(spread) or spread < 0:
            raise ValueError(f"spread must be a finite number >= 0, got {spread!r}")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "drift", drift)
        object.__setattr__(self, "spread", spread)

    @property
    def dim(self) -> int:
        return len(self.center)

    def center_at(self, tick: float = 0) -> Point:
        """Centre of this strain at ``tick`` (mutation / drift applied)."""
        if tick < 0:
            raise ValueError(f"tick must be >= 0, got {tick!r}")
        return tuple(
            _reflect01(c + d * tick) for c, d in zip(self.center, self.drift)
        )


#: Built-in strains.  Centres sit well away from the self cluster; drifts
#: are small per tick (a strain takes tens of ticks to move one detector
#: radius) but relentless, which is what defeats static signatures.
STRAINS: dict[str, Strain] = {
    "alpha": Strain(
        name="alpha",
        center=(0.75, 0.70, 0.65, 0.70),
        drift=(0.004, -0.006, 0.005, -0.003),
    ),
    "beta": Strain(
        name="beta",
        center=(0.70, 0.25, 0.75, 0.30),
        drift=(-0.005, 0.004, -0.004, 0.006),
    ),
    "gamma": Strain(
        name="gamma",
        center=(0.25, 0.75, 0.30, 0.75),
        drift=(0.006, 0.003, -0.005, -0.004),
    ),
    "delta": Strain(
        name="delta",
        center=(0.80, 0.80, 0.25, 0.25),
        drift=(-0.003, -0.005, 0.006, 0.004),
    ),
}

#: Strain names in a stable order.
STRAIN_NAMES: tuple[str, ...] = tuple(STRAINS)

#: Ticks of drift per generation for integer (generation) strain selectors.
GENERATION_TICKS = 5

StrainLike = Union[Strain, str, int]


def get_strain(strain: StrainLike) -> Strain:
    """Resolve a strain selector to a :class:`Strain`.

    Selectors: a ``Strain`` (itself), a built-in name (``"alpha"`` …
    ``"delta"``, distinct lineages), or a non-negative int *generation*
    of the primary (alpha) lineage -- generation ``g`` is alpha drifted
    by ``g * GENERATION_TICKS`` ticks, so larger generations are more
    mutated and a large index is effectively a new strain.
    """
    if isinstance(strain, Strain):
        return strain
    if isinstance(strain, str):
        try:
            return STRAINS[strain]
        except KeyError:
            raise ValueError(
                f"unknown strain {strain!r}; known: {sorted(STRAINS)}"
            ) from None
    if isinstance(strain, int) and not isinstance(strain, bool):
        if strain < 0:
            raise ValueError(f"strain generation must be >= 0, got {strain}")
        base = STRAINS["alpha"]
        return Strain(
            name=f"alpha-gen{strain}",
            center=base.center_at(strain * GENERATION_TICKS),
            drift=base.drift,
            spread=base.spread,
        )
    raise TypeError(
        f"strain must be a Strain, name, or generation int, got {type(strain).__name__}"
    )


def _check_n_dim(n: int, dim: int) -> None:
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError(f"n must be a non-negative int, got {n!r}")
    if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1:
        raise ValueError(f"dim must be a positive int, got {dim!r}")


def _sample(rng: random.Random, center: Point, spread: float, n: int) -> list[Point]:
    return [
        tuple(_clip01(rng.gauss(c, spread)) for c in center)
        for _ in range(n)
    ]


def self_traffic(
    rng: random.Random, n: int, dim: int = DEFAULT_DIM
) -> list[Point]:
    """Return ``n`` simulated legitimate-traffic points in ``[0, 1]^dim``."""
    _check_n_dim(n, dim)
    return _sample(rng, _extend(SELF_CENTER, dim), SELF_SPREAD, n)


def attack_traffic(
    rng: random.Random,
    n: int,
    strain: StrainLike = 0,
    tick: float = 0,
    dim: int = DEFAULT_DIM,
) -> list[Point]:
    """Return ``n`` simulated attack points from ``strain`` at ``tick``.

    ``strain`` may be a :class:`Strain`, a built-in name (``"alpha"`` …
    ``"delta"``), or an int generation of the alpha lineage (see
    :func:`get_strain`).  Larger ``tick`` means the strain has mutated
    further from its centre at tick 0.
    """
    _check_n_dim(n, dim)
    resolved = get_strain(strain)
    if isinstance(strain, Strain) and dim != resolved.dim:
        raise ValueError(
            f"dim={dim} disagrees with strain {resolved.name!r} ({resolved.dim}-d)"
        )
    center = _extend(resolved.center_at(tick), dim)
    return _sample(rng, center, resolved.spread, n)


def strain_center(
    strain: StrainLike = 0, tick: float = 0, dim: int = DEFAULT_DIM
) -> Point:
    """Centre of ``strain`` at ``tick`` -- where its traffic concentrates."""
    _check_n_dim(0, dim)
    return _extend(get_strain(strain).center_at(tick), dim)


__all__ = [
    "ATTACK_SPREAD",
    "DEFAULT_DIM",
    "GENERATION_TICKS",
    "SELF_CENTER",
    "SELF_SPREAD",
    "STRAINS",
    "STRAIN_NAMES",
    "Strain",
    "StrainLike",
    "attack_traffic",
    "get_strain",
    "self_traffic",
    "strain_center",
]
