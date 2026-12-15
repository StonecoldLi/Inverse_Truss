"""Read-only APDL-to-neutral conversion and double-precision truss operators."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

PROBE = Path(__file__).resolve().parent
ROOT = PROBE.parents[2]
STAGE = ROOT / "stage_2"
FRAMEWORK = STAGE / "damage_inverse_framework_2"
RAW = STAGE / "test_1/dataset_v2"
USRP = STAGE / "usrp_v0_1/dataset_v2"
for source in (FRAMEWORK / "src", *(STAGE / name for name in (
    "stage2_physics", "stage3_usrp", "stage5_usrp_inverse", "stage6_usrp_inverse",
))):
    sys.path.insert(0, str(source))

import convert as legacy_converter
from convert import usrp
from truss_inverse2.io import read_whitespace_table
from usrp_inverse_dataset import _bc_from_entries, _loads_from_entries

AREA = "axial_area_loss"
MODULUS = "axial_modulus_loss"
MECHANISMS = {1: AREA, 2: MODULUS}
TYPE_CODES = {mechanism: code for code, mechanism in MECHANISMS.items()}
NEUTRAL_VERSION = "p1-a1-neutral-2"
ARCHIVED = "archived_ansys_case"
CONTROLLED = "equal_ea_modulus_replay"
PYTHON_MODAL = "Python/NumPy consistent-mass truss FE"


@dataclass(frozen=True)
class MemberLoss:
    member_id: int
    mechanism: str
    ratio: float

    def __post_init__(self):
        if self.member_id <= 0 or self.mechanism not in TYPE_CODES or not 0 < self.ratio < 1:
            raise ValueError(f"Invalid member loss: {self}")


def read_losses(table: dict) -> tuple[MemberLoss, ...]:
    losses = []
    for member_id, code, ratio in zip(
        table["member_id"], table["damage_type"], table["damage_ratio"], strict=True,
    ):
        if (member_id, code, ratio) == (0, 0, 0):
            continue
        if member_id != int(member_id) or code not in MECHANISMS:
            raise ValueError(f"Invalid APDL damage row: {(member_id, code, ratio)}")
        losses.append(MemberLoss(int(member_id), MECHANISMS[int(code)], float(ratio)))
    if len(losses) != len({loss.member_id for loss in losses}):
        raise ValueError("Duplicate member damage rows")
    return tuple(losses)


def parameter_factors(member_ids, losses):
    rows = {member_id: i for i, member_id in enumerate(member_ids)}
    area = np.ones(len(rows))
    modulus = np.ones(len(rows))
    for loss in losses:
        factors = area if loss.mechanism == AREA else modulus
        factors[rows[loss.member_id]] = 1 - loss.ratio
    return area, modulus


def decode_record(record: dict) -> tuple[MemberLoss, ...]:
    if record["schema_version"] != NEUTRAL_VERSION:
        raise ValueError("Expected the P1-A1 neutral schema")
    state = record["state"]
    losses = tuple(MemberLoss(**row) for row in state["members"])
    actual_mechanisms = sorted({loss.mechanism for loss in losses})
    members = {row["id"] for row in record["topology"]["members"]}
    metadata = record["metadata"]
    capability = record["capability_profile"]
    if (len(losses) != state["damage_count"] or len(losses) != metadata["n_damage"]
            or len(losses) != len({loss.member_id for loss in losses})
            or any(loss.member_id not in members for loss in losses)
            or state["damage_mechanism"] != actual_mechanisms):
        raise ValueError("Inconsistent neutral damage labels")
    origin = metadata["record_origin"]
    if origin not in (ARCHIVED, CONTROLLED):
        raise ValueError(f"Unknown neutral record origin: {origin}")
    replay = origin == CONTROLLED
    expected_capability = [MODULUS] if replay else sorted(TYPE_CODES)
    if capability["damage_mechanism"] != expected_capability or (replay and actual_mechanisms != [MODULUS]):
        raise ValueError("Inconsistent neutral mechanism capability")
    if replay and (capability["quality_level"] != "probe_only"
                   or record["split_role"] != "unassigned" or record["split_roles"]):
        raise ValueError("Controlled replay must be outside archive splits")
    if (metadata["archived_case"]["case_id"] != record["case_id"]
            or not metadata["archived_case"]["file_hashes"]
            or any(key in metadata for key in ("source_solver", "original_file_hashes"))
            or any(record["observations"][key]["provenance"] != expected
                   for key, expected in observation_provenance(metadata).items())):
        raise ValueError("Inconsistent neutral observation provenance")
    return losses


def observation_provenance(metadata):
    archived = metadata["archived_case"]
    source = {"solver": archived["solver"], "archived_case_id": archived["case_id"]}
    if metadata["record_origin"] == CONTROLLED:
        return {
            "static_displacements": {**source, "kind": "archived_equal_ea_static"},
            "natural_frequencies": {**source, "kind": "recomputed", "solver": PYTHON_MODAL},
        }
    return {
        name: {**source, "kind": "archived"}
        for name in ("static_displacements", "natural_frequencies")
    }


def encode_record(legacy_record: dict, losses: tuple[MemberLoss, ...], *, controlled_replay=False) -> dict:
    record = deepcopy(usrp.strip_audit(legacy_record))
    record["schema_version"] = NEUTRAL_VERSION
    record["state"] = {
        "damage_count": len(losses),
        "damage_mechanism": sorted({loss.mechanism for loss in losses}),
        "members": [asdict(loss) for loss in losses],
        "state_space": record["state"]["state_space"],
    }
    metadata = record["metadata"]
    metadata["record_origin"] = CONTROLLED if controlled_replay else ARCHIVED
    metadata["archived_case"] = {
        "case_id": record["case_id"], "solver": metadata.pop("source_solver"),
        "file_hashes": metadata.pop("original_file_hashes"),
    }
    capability = record["capability_profile"]
    # Capability is the mechanism scope of the schema or experiment, independent
    # of which archive members are damaged. Actual mechanisms remain in state.
    capability["damage_mechanism"] = [MODULUS] if controlled_replay else sorted(TYPE_CODES)
    capability["limitations"].remove("single_damage_mechanism")
    if controlled_replay:
        capability["limitations"].remove("synthetic_ansys")
        capability["limitations"].append("controlled_equal_ea_replay")
        capability["quality_level"] = "probe_only"
        record["split_role"], record["split_roles"] = "unassigned", {}
    for name, source in observation_provenance(metadata).items():
        record["observations"][name]["provenance"] = source
    decode_record(record)
    return record


def convert_neutral(case, healthy_id: int, role: str, controlled_tables=None) -> tuple[dict, dict]:
    """Run the actual old converter in memory and replace its lossy state from APDL."""
    converter_args = (case, "dataset_v2", role, {"interpolation": role}, healthy_id)
    if controlled_tables is None:
        legacy, checks = legacy_converter.convert_case(*converter_args)
        raw_table = read_whitespace_table(case.case_dir / "damage_label.txt")
        elements = read_whitespace_table(case.case_dir / "element_response.txt")
    else:
        # Replay the real entry point with paired in-memory APDL tables. The
        # original paths and their hashes identify the source geometry only.
        with patch.object(legacy_converter, "read_case", return_value=controlled_tables):
            legacy, checks = legacy_converter.convert_case(*converter_args)
        _, elements, raw_table, _, _ = controlled_tables
    losses = read_losses(raw_table)
    neutral = encode_record(legacy, losses, controlled_replay=controlled_tables is not None)
    members = neutral["topology"]["members"]
    ids = [member["id"] for member in members]
    np.testing.assert_array_equal(elements["element_id"], ids)
    area_factor, e_factor = parameter_factors(ids, losses)
    np.testing.assert_allclose(elements["area"], [m["nominal_area"] * a for m, a in zip(members, area_factor)], rtol=1e-12, atol=0)
    np.testing.assert_allclose(elements["E"], [m["nominal_modulus"] * e for m, e in zip(members, e_factor)], rtol=1e-12, atol=0)
    raw_by_id = {loss.member_id: loss for loss in losses}
    for member_id, code, ratio in zip(ids, elements["damage_type"], elements["damage_ratio"], strict=True):
        loss = raw_by_id.get(member_id)
        if (code, ratio) != ((0, 0) if loss is None else (TYPE_CODES[loss.mechanism], loss.ratio)):
            raise ValueError(f"APDL damage tables differ on member {member_id}")
    restored = json.loads(json.dumps(neutral, allow_nan=False))
    if restored != neutral:
        raise ValueError("Complete neutral record changed after JSON serialization")
    decoded = decode_record(restored)
    raw_rows = [(int(i), int(c), float(r)) for i, c, r in zip(
        raw_table["member_id"], raw_table["damage_type"], raw_table["damage_ratio"], strict=True,
    ) if r > 0]
    reconstructed_rows = [(x.member_id, TYPE_CODES[x.mechanism], x.ratio) for x in decoded]
    mistags = [
        {"member_id": label["member_id"], "raw_type": TYPE_CODES[raw_by_id[label["member_id"]].mechanism],
         "raw_mechanism": raw_by_id[label["member_id"]].mechanism, "legacy_parameter": label["parameter"]}
        for label in legacy["state"]["members"]
        if label["parameter"] == "area" and raw_by_id[label["member_id"]].mechanism == MODULUS
    ]
    archived = load_json(USRP / f"case_{case.case_id:06d}.json")
    return neutral, {
        "case_id": case.case_id, "raw_rows": raw_rows, "reconstructed_rows": reconstructed_rows,
        "roundtrip_errors": sum(before != after for before, after in zip(raw_rows, reconstructed_rows, strict=True)),
        "legacy_mistags": mistags, "legacy_checks": checks,
        "legacy_state_matches_archived": legacy["state"] == archived["state"],
        "controlled_replay": controlled_tables is not None,
        "neutral_record_summary": {
            "schema_version": restored["schema_version"], "state_mechanisms": restored["state"]["damage_mechanism"],
            "capability_mechanisms": restored["capability_profile"]["damage_mechanism"],
            "quality_level": restored["capability_profile"]["quality_level"],
            "split_role": restored["split_role"], "record_origin": restored["metadata"]["record_origin"],
            "observation_provenance": {
                name: restored["observations"][name]["provenance"]
                for name in ("static_displacements", "natural_frequencies")
            },
        },
    }


def modulus_replay_tables(case, area_record):
    nodes, elements, damage, modal, energy = legacy_converter.read_case(case.case_dir, "dataset_v2")
    members = area_record["topology"]["members"]
    area_losses = decode_record(area_record)
    if not area_losses or any(loss.mechanism != AREA for loss in area_losses):
        raise ValueError("A damaged area-only raw case is required for the equivalent modulus replay")
    modulus_losses = tuple(MemberLoss(loss.member_id, MODULUS, loss.ratio) for loss in area_losses)
    factors = parameter_factors([m["id"] for m in members], modulus_losses)
    elements["area"] = np.array([m["nominal_area"] for m in members]) * factors[0]
    elements["E"] = np.array([m["nominal_modulus"] for m in members]) * factors[1]
    elements["damage_type"][elements["damage_ratio"] > 0] = TYPE_CODES[MODULUS]
    damage["damage_type"][damage["damage_ratio"] > 0] = TYPE_CODES[MODULUS]
    operators = TrussOperators.from_record(area_record)
    k, m = operators.matrices(*factors)
    eigenvalues, _ = modes(k, m, vectors=False)
    n_modes = len(modal["frequency_hz"])
    modal["frequency_hz"] = np.sqrt(eigenvalues[:n_modes]) / (2 * np.pi)
    return nodes, elements, damage, modal, energy


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


class TrussOperators:
    """Axial stiffness and consistent translational mass on free x/z DOFs."""

    def __init__(self, coords, pairs, lengths, area, modulus, density, bc, loads):
        self.free = ~np.asarray(bc, dtype=bool).reshape(-1)
        self.loads = np.asarray(loads).reshape(-1)[self.free]
        self.n_members = len(pairs)
        n_dofs = self.free.size
        direction = (coords[pairs[:, 1]] - coords[pairs[:, 0]]) / lengths[:, None]
        dofs = (2 * pairs[:, :, None] + np.arange(2)).reshape(-1, 4)
        bar = np.concatenate((-direction, direction), axis=1)
        local_k = (area * modulus / lengths)[:, None, None] * bar[:, :, None] * bar[:, None, :]
        template = np.kron(np.array([[2, 1], [1, 2]]), np.eye(2)) / 6
        local_m = (np.asarray(density) * area * lengths)[:, None, None] * template
        member = np.arange(self.n_members)[:, None, None]
        k = np.zeros((self.n_members, n_dofs, n_dofs))
        m = np.zeros_like(k)
        indices = (member, dofs[:, :, None], dofs[:, None, :])
        k[indices] = local_k
        m[indices] = local_m
        self.element_k = k[:, self.free][:, :, self.free].copy()
        self.element_m = m[:, self.free][:, :, self.free].copy()
        self.k0 = self.element_k.sum(axis=0)
        self.m0 = self.element_m.sum(axis=0)

    @classmethod
    def from_record(cls, record):
        nodes = record["topology"]["nodes"]
        members = record["topology"]["members"]
        coords = np.asarray([(node["x"], node["z"]) for node in nodes])
        rows = {node["id"]: i for i, node in enumerate(nodes)}
        pairs = np.asarray([[rows[i] for i in m["endpoints"]] for m in members])
        length, area, modulus, density = np.asarray([
            [m[k] for k in ("length", "nominal_area", "nominal_modulus", "density")]
            for m in members
        ]).T
        bc = _bc_from_entries(record["physics"]["boundary_conditions"]["entries"], len(nodes), rows)
        loads = _loads_from_entries(record["physics"]["loads"]["entries"], len(nodes), rows)
        return cls(coords, pairs, length, area, modulus, density, bc, loads)

    def matrices(self, area_factor, modulus_factor):
        dk = np.einsum("...e,eij->...ij", area_factor * modulus_factor - 1, self.element_k)
        dm = np.einsum("...e,eij->...ij", area_factor - 1, self.element_m)
        return self.k0 + dk, self.m0 + dm

    def responses(self, area_factor, modulus_factor, n_modes=8):
        k, m = self.matrices(area_factor, modulus_factor)
        rhs = np.broadcast_to(self.loads, k.shape[:-1])
        u = np.linalg.solve(k, rhs[..., None])[..., 0]
        eigenvalues, _ = modes(k, m, vectors=False)
        if eigenvalues.shape[-1] < n_modes or np.any(eigenvalues[..., :n_modes] <= 0):
            raise ValueError("Insufficient positive modes on free DOFs")
        return u, np.log(np.sqrt(eigenvalues[..., :n_modes]) / (2 * np.pi))

    def modal_tensors(self, damage, mechanism):
        """Assemble K/M with Torch operations on an autograd-compatible damage tensor."""
        if mechanism not in TYPE_CODES:
            raise ValueError(f"Unknown mechanism: {mechanism}")
        tensor = lambda value: torch.as_tensor(value, dtype=damage.dtype, device=damage.device)
        k = tensor(self.k0) - torch.einsum("e,eij->ij", damage, tensor(self.element_k))
        m = tensor(self.m0)
        if mechanism == AREA:
            m = m - torch.einsum("e,eij->ij", damage, tensor(self.element_m))
        return k, m


def modes(k, m, vectors=True):
    factor = np.linalg.cholesky(m)
    reduced = np.linalg.solve(factor, np.linalg.solve(factor, k).swapaxes(-1, -2)).swapaxes(-1, -2)
    symmetric = (reduced + reduced.swapaxes(-1, -2)) / 2
    if not vectors:
        return np.linalg.eigvalsh(symmetric), None
    eigenvalues, basis = np.linalg.eigh(symmetric)
    return eigenvalues, np.linalg.solve(factor.swapaxes(-1, -2), basis)


def differentiable_eigenvalues(k, m):
    factor = torch.linalg.cholesky(m)
    left = torch.linalg.solve_triangular(factor, k, upper=False)
    reduced = torch.linalg.solve_triangular(factor, left.T, upper=False).T
    return torch.linalg.eigvalsh((reduced + reduced.T) / 2)


def modal_derivative(eigenvalues, basis, dk, dm):
    return (np.einsum("ik,ij,jk->k", basis, dk, basis)
            - eigenvalues * np.einsum("ik,ij,jk->k", basis, dm, basis))


def principal_angles(basis_a, basis_b, reference_mass):
    factor = np.linalg.cholesky(reference_mass)
    qa, _ = np.linalg.qr(factor.T @ basis_a)
    qb, _ = np.linalg.qr(factor.T @ basis_b)
    residual = qb - qa @ (qa.T @ qb)
    return np.arcsin(np.clip(np.linalg.svd(residual, compute_uv=False), 0, 1))
