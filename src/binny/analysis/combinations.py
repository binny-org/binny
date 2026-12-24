"""Tomographic bin combinations and selection."""

from __future__ import annotations

from itertools import combinations_with_replacement, product

import numpy as np

from binny.analysis._selection import select_combinations
from binny.tomography.core import Tomography


def bin_combinations(
    tomo: Tomography,
    *others: Tomography,
    order: int | None = None,
    topology: str = "cartesian",
    where: str | None = None,
    metrics: dict | None = None,
) -> list[tuple[int, ...]]:
    """Return tomographic bin combinations with an explicit topology.

    A single tomography is repeated according to order, defaulting to
    two. Multiple tomographies define independent index domains.

    Cartesian products impose no symmetry. Restricted topologies
    require identical ordered index domains.
    """
    if order is not None and (
        isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1
    ):
        raise ValueError("order must be a positive integer.")

    if others:
        samples = (tomo, *others)
        if order is not None and order != len(samples):
            raise ValueError("order must match the number of tomographies.")
    else:
        samples = (tomo,) * (2 if order is None else order)

    combinations = _generate_combinations(samples, topology)

    if where is None:
        return combinations

    return select_combinations(combinations, samples, where=where, metrics=metrics)


def _generate_combinations(samples, topology):
    """Generate combinations according to the requested topology."""
    keys = [sample.bin_indices for sample in samples]
    order = len(keys)

    if topology == "cartesian":
        return list(product(*keys))

    pair_conditions = {
        "upper": lambda i, j: i <= j,
        "lower": lambda i, j: i >= j,
        "strict_upper": lambda i, j: i < j,
        "strict_lower": lambda i, j: i > j,
        "off_diagonal": lambda i, j: i != j,
    }

    if topology not in ("nondecreasing", "diagonal", *pair_conditions):
        raise ValueError(f"Unknown topology: {topology!r}.")

    if any(list(k) != list(keys[0]) for k in keys[1:]):
        raise ValueError("Restricted topologies require identical index domains.")

    if topology == "nondecreasing":
        return list(combinations_with_replacement(keys[0], order))

    if topology == "diagonal":
        return [(i,) * order for i in keys[0]]

    if order != 2:
        raise ValueError(f"Topology {topology!r} requires order=2.")

    condition = pair_conditions[topology]

    return [(i, j) for i, j in product(*keys) if condition(i, j)]


def bin_pairs(
    tomo: Tomography,
    other: Tomography | None = None,
    *,
    topology: str = "cartesian",
    where: str | None = None,
    metrics: dict | None = None,
) -> list[tuple[int, int]]:
    """Return tomographic bin pairs with an explicit topology."""
    samples = (tomo,) if other is None else (tomo, other)
    return bin_combinations(
        *samples,
        order=2,
        topology=topology,
        where=where,
        metrics=metrics,
    )


__all__ = [
    "bin_combinations",
    "bin_pairs",
]
