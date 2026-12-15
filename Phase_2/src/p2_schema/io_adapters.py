"""Read-only, explicitly bounded readers for the six P2.0 historical inputs."""

from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


_A = "Phase_1/probes/p1_a3a_multiload_schema"
_B = "Phase_1/probes/p1_a3b_mst_reconcile"
_M = "Phase_1/MST_ref_data_v2"
_INPUTS = (
    ("grid_625", f"{_A}/grid_625.json", (145, 625), 0.0, "program float64"),
    ("grid_625", f"{_B}/_batch_preflight/neutral_a3a.json", (145, 625), 1e-9,
     "MST preflight /NODECORD2/ printed at nine decimal places; normalized JSON"),
    ("02_l_saddle", f"{_M}/02_l_saddle/model.dat", (37, 112), 1e-4, "four-decimal deck N records"),
    ("02_l_saddle", f"{_B}/neutral/02_l_saddle.json", (37, 112), 0.0,
     "normalized program float64; no additional rounding after source-text parse"),
    ("03_box_truss", f"{_M}/03_box_truss/model.dat", (28, 83), 1e-4, "four-decimal deck N records"),
    ("03_box_truss", f"{_B}/neutral/03_box_truss.json", (28, 83), 0.0,
     "normalized program float64; no additional rounding after source-text parse"),
)
_IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
_FLIP_Z = ((1, 0, 0), (0, 1, 0), (0, 0, -1))


@dataclass(frozen=True)
class LegacyGeometry:
    source_id: str
    source_path: str
    source_sha256: str
    source_bytes: int
    source_schema: str
    project_id: str
    parent_design_id: str
    source_length: str
    source_convention: str
    to_si: tuple
    coordinate_quantum_m: float
    precision_evidence: str
    node_ids: tuple
    member_ids: tuple
    xyz_m: np.ndarray
    edges: np.ndarray
    member_roles: tuple
    unknown_reason: dict
    source_xyz: tuple
    source_members: tuple

    def provenance(self):
        return {
            "source_id": self.source_id, "source_path": self.source_path,
            "sha256": self.source_sha256, "bytes": self.source_bytes,
            "source_schema": self.source_schema, "project_id": self.project_id,
            "parent_design_id": self.parent_design_id, "source_length": self.source_length,
            "source_convention": self.source_convention, "length_to_si": 1.0,
            "axis_to_si": self.to_si, "axis_from_si": self.to_si,
            "coordinate_quantum_m": self.coordinate_quantum_m, "precision_evidence": self.precision_evidence,
            "nodes": len(self.node_ids), "members": len(self.member_ids),
            "purpose": "legacy_geometry_regression", "training_eligible": False,
            "unknown_reason": self.unknown_reason,
        }

    def independent_truth(self):
        """Return source rows captured before coordinate and endpoint normalization."""
        return {
            "source_xyz_by_id": {str(node): list(xyz) for node, xyz in zip(self.node_ids, self.source_xyz, strict=True)},
            "source_members": [
                {"id": str(member), "ends": list(map(str, ends)), "role": role}
                for member, ends, role in self.source_members
            ],
            "source_convention": self.source_convention,
            "source_length": self.source_length,
            "coordinate_quantum_m": self.coordinate_quantum_m,
        }

    def precision_trace(self):
        program = self.source_schema != "MST_APDL_deck"
        prior_native_step = None if program and self.coordinate_quantum_m == 0.0 else self.coordinate_quantum_m
        return {
            "source_id": self.source_id,
            "archive_coordinate_step_m": self.coordinate_quantum_m,
            "prior_conversion_source_step_m": prior_native_step,
            "precision_basis": self.precision_evidence,
            "convention_basis": {
                "p1-a3b-mst-neutral-2": "coordinate_system on the archived normalized JSON",
                "MST_APDL_deck": "paired MST export convention and Phase 1 parse_mst_sample.py source flip",
                "p1-a3a-neutral-1": "Phase 1 parametric generator +Z up; MST-derived preflight provenance also states right-handed Z up",
            }[self.source_schema],
        }


def _read_deck(payload):
    nodes, members = [], []
    current_section = None
    pending = None
    for line in payload.decode("ascii").splitlines():
        fields = [part.strip() for part in line.partition("!")[0].split(",")]
        command = fields[0].upper()
        if command == "N" and len(fields) == 5:
            coordinates = tuple(Decimal(value) for value in fields[2:])
            if any(value.as_tuple().exponent != -4 for value in coordinates):
                raise ValueError("archive_coordinate_precision")
            nodes.append((int(fields[1]), coordinates))
        elif command == "REAL" and len(fields) == 2:
            current_section = int(fields[1])
        elif command == "FLST":
            if pending is not None:
                raise ValueError("unconsumed_deck_edge")
            if fields == ["FLST", "2", "2", "1"]:
                pending = []
        elif command == "FITEM" and pending is not None:
            if len(fields) != 3 or fields[1] != "2":
                raise ValueError("archive_deck_edge_item")
            pending.append(int(fields[2]))
        elif command == "E":
            if fields != ["E", "P51X"] or pending is None or len(pending) != 2 or current_section is None:
                raise ValueError("archive_deck_edge")
            members.append((len(members) + 1, tuple(pending), f"MST_circular_tube_{current_section}"))
            pending = None
    if pending is not None:
        raise ValueError("unconsumed_deck_edge")
    return nodes, members, "MST_APDL_deck"


def _read_json(payload):
    record = json.loads(payload)
    if record["units"]["length"] != "m":
        raise ValueError("archive_source_unit")
    axes = record.get("coordinate_system")
    if axes is not None and axes != {"handedness": "right", "positive_z": "up"}:
        raise ValueError("archive_source_axes")
    model = record["model"]
    return (
        [(node["id"], node["xyz_m"]) for node in model["nodes"]],
        [(member["id"], tuple(member["endpoints"]), member["role"]) for member in model["members"]],
        record["schema_version"],
    )


def _adapt(root: Path, entry):
    project, relative, counts, quantum, precision = entry
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or path.stat().st_size > 512 * 1024:
        raise ValueError("archive_probe_boundary")
    payload = path.read_bytes()
    deck = path.suffix == ".dat"
    nodes, members, version = _read_deck(payload) if deck else _read_json(payload)
    if (len(nodes), len(members)) != counts:
        raise ValueError("archive_geometry_counts")
    node_ids = tuple(row[0] for row in nodes)
    member_ids = tuple(row[0] for row in members)
    node_index = {label: position for position, label in enumerate(node_ids)}
    if len(node_index) != len(node_ids) or len(set(member_ids)) != len(member_ids):
        raise ValueError("archive_duplicate_ids")
    transform = _FLIP_Z if deck else _IDENTITY
    source_xyz = np.asarray([row[1] for row in nodes], dtype=np.float64)
    xyz_m = source_xyz * np.diag(transform)
    # The inverse is the same diagonal matrix, with no division or quantization.
    if not np.array_equal(xyz_m * np.diag(transform), source_xyz):
        raise ValueError("archive_axis_inverse")
    edges = np.asarray(
        [[node_index[label] for label in row[1]] for row in members], dtype=np.int64
    )
    if not np.isfinite(xyz_m).all() or len(np.unique(xyz_m, axis=0)) != len(nodes):
        raise ValueError("archive_node_coordinates")
    if len(np.unique(np.sort(edges, axis=1), axis=0)) != len(edges) or np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError("archive_duplicate_or_zero_edge")
    if float(np.max(np.ptp(xyz_m[:, :2], axis=0))) < 1.0:
        raise ValueError("archive_independent_span_scale")
    xyz_m.flags.writeable = False
    edges.flags.writeable = False
    digest = sha256(payload).hexdigest()
    return LegacyGeometry(
        source_id=f"sha256:{digest}", source_path=relative, source_sha256=digest,
        source_bytes=len(payload), source_schema=version, project_id=project,
        parent_design_id=f"phase1:{project}", source_length="m",
        source_convention="left_handed_z_down" if deck else "right_handed_z_up",
        to_si=transform, coordinate_quantum_m=quantum, precision_evidence=precision,
        node_ids=node_ids, member_ids=member_ids, xyz_m=xyz_m, edges=edges,
        member_roles=tuple(row[2] for row in members),
        unknown_reason={
            "surface": "Historical geometry has no verified curvature parameterization.",
            "mechanics_and_loads": "Mass layers, supports and force cases are outside this adapter.",
            "response": "No response or training eligibility is inferred from the geometry.",
        },
        source_xyz=tuple(tuple(float(coord) for coord in row[1]) for row in nodes),
        source_members=tuple(members),
    )


def load_historical(root: Path):
    root = Path(root).resolve(strict=True)
    return [_adapt(root, entry) for entry in _INPUTS]
