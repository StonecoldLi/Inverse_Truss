"""Calibration-side utility for the registered C2 development fixture only.

Inputs are the complete nominal healthy FE solution (metres) and the registered
full 72-point order. A mask, selected readings or a damage state is never an
input for computing sigma. This helper does not change worker.accept().
"""
from dataclasses import dataclass
import numpy as np

LOADS = ("C06", "W+X")
PREFIXES = (72, 36, 18, 8, 4, 1)
REGISTERED_MM = (0.014746979064448346, 0.01)


def require(condition, what):
    if not condition:
        raise ValueError(what)


def require_sigma(values):
    a = np.asarray(values)
    require(a.shape == (2,) and a.dtype.kind == "f"
            and np.array_equal(a, REGISTERED_MM), "registered sigma")


@dataclass(frozen=True)
class FixedScale:
    nodes: tuple
    rms_mm: tuple

    def for_prefix(self, ordered_nodes, loads=LOADS, *, declared=None):
        """Return the pinned pair, with no access to displacement data."""
        picked = tuple(ordered_nodes)
        require(tuple(loads) == LOADS, "load order")
        require(len(picked) in PREFIXES and picked == self.nodes[:len(picked)], "physical order")
        if declared is not None:
            require_sigma(declared)
        return REGISTERED_MM


def from_healthy(model, layout, healthy_free_m):
    """Use trusted original numbering. Realign any renamed model before calling."""
    require(tuple(model["loads"]) == LOADS, "load order")
    require_sigma(model["sigma_mm"])
    require(model["units"] == "m,N,kg,Pa", "SI model")
    free = np.asarray(model["free"])
    require(free.shape == (260,) and free.dtype.kind in "iu"
            and np.array_equal(np.sort(np.r_[free, model["fixed"]]), np.arange(294)), "partition")
    u = np.asarray(healthy_free_m)
    require(u.shape == (260, 2) and u.dtype.kind == "f" and u.dtype.itemsize == 8
            and np.isfinite(u).all(), "complete FP64 solution")
    require(len(layout) == 72 and [int(r["rank"]) for r in layout] == list(range(1, 73)),
            "all Z ranks")
    rows = np.array([int(r["free_row"]) for r in layout])
    require(np.array_equal(np.sort(rows), np.flatnonzero(free % 3 == 2)), "free Z coverage")
    dofs = free[rows]
    nodes = tuple(model["node_ids"][i // 3] for i in dofs)
    require(np.array_equal(dofs, [int(r["dof"]) for r in layout])
            and tuple(r["node"] for r in layout) == tuple(model["sensors"]) == nodes,
            "layout mapping")
    # Keep the original accumulation order. Recomputed values verify the pin,
    # but independent solver rounding must not change the registered pair.
    rms = np.sqrt(np.mean((u[rows] * 1000.)**2, axis=0))
    require(np.max(abs(np.maximum(.005*rms, .01) - REGISTERED_MM)) < 1e-12,
            "full nominal scale")
    return FixedScale(nodes, tuple(rms.tolist()))
