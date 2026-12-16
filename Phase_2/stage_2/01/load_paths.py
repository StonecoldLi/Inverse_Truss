"""01 healthy load paths. The support split is an opt-in diagnostic on frozen weights."""
from functools import lru_cache

from common import BASIS, Pilot, need, np, read
from Phase_2.src.p2_apdl import plan
import torch


def free_response(net, inputs):
    """Zero prescribed displacement only. Keep full SI forces intact, including in packed graphs."""
    force = inputs["force"]
    c = inputs["support"]
    full = force.reshape(-1)
    free = full.index_fill(0, c, 0.).view_as(force)
    u, n, internal = net(dict(inputs, force=free))
    return u, n, internal - full.index_select(0, c)


class SplitSupport(torch.nn.Module):
    """No new parameters. Checkpoints store the inner operator in its original layout."""
    def __init__(self, operator):
        super().__init__()
        self.operator = operator

    def forward(self, inputs):
        return free_response(self.operator, inputs)


@lru_cache(maxsize=4)
def _source(role):
    return Pilot(role)


@lru_cache(maxsize=36)
def _reference(tag):
    """Read the original ordered D′ load table independently of the evaluation tensors."""
    role = read("index.json")[tag]["role"]
    loads = _source(role).loads(tag)
    bases, combos = loads["bases"], loads["combos"]
    need(tuple(b["id"] for b in bases) == BASIS == plan.BASE, "source_basis:" + tag)
    ref = plan.coefficients()
    need([c["id"] for c in combos] == list(ref), "source_cases:" + tag)
    matrix = np.stack(list(ref.values()))
    need(np.array_equal(matrix, [c["coefficients"] for c in combos]), "source_matrix:" + tag)
    return np.stack([b["actual_force_N"] for b in bases]), matrix


def fixed_matrix(tag, names, forces, coefficients):
    """Only the declared 24 combinations can use the published 8-basis evaluation."""
    need(tuple(names) == BASIS, "basis_order:" + tag)
    expected_f, expected_c = _reference(tag)
    for value, ref, key in ((forces, expected_f, "basis_forces"),
                            (coefficients, expected_c, "basis_coefficients")):
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        a = np.asarray(value)
        need(a.dtype in (np.float32, np.float64) and np.array_equal(a, ref.astype(a.dtype)),
             key + ":" + tag)
    return coefficients
