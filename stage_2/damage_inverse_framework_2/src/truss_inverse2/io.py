from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


REQUIRED_CASE_FILES = (
    "case_information.txt",
    "node_response.txt",
    "element_response.txt",
    "damage_label.txt",
    "modal_summary.txt",
)


@dataclass(frozen=True)
class CaseInfo:
    case_id: int
    structure_type: int
    case_in_type: int
    geometry_group_id: int
    damage_variant: int
    geometry_seed: int
    damage_seed: int
    load_seed: int
    n_panels: int
    n_levels: int
    panel_length: float
    height: float
    span: float
    tower_base_width: float
    tower_taper: float
    n_nodes: int
    n_elements: int
    n_damage: int
    n_loads: int
    case_dir: Path

    @property
    def group_key(self) -> tuple[int, int]:
        return self.structure_type, self.geometry_group_id

    def to_jsonable(self) -> dict:
        result = asdict(self)
        result["case_dir"] = str(self.case_dir)
        return result


def read_whitespace_table(path: str | Path) -> dict[str, np.ndarray]:
    """Read the APDL whitespace table while preserving its header names."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as stream:
        header = stream.readline().strip().split()
    if not header:
        raise ValueError(f"Missing header: {path}")
    values = np.loadtxt(path, skiprows=1, dtype=np.float64, ndmin=2)
    if values.shape[1] != len(header):
        raise ValueError(
            f"Column mismatch in {path}: header={len(header)}, data={values.shape[1]}"
        )
    return {name: values[:, i] for i, name in enumerate(header)}


def _as_int(row: dict[str, np.ndarray], name: str) -> int:
    return int(round(float(row[name][0])))


def read_case_info(case_dir: str | Path) -> CaseInfo:
    case_dir = Path(case_dir)
    row = read_whitespace_table(case_dir / "case_information.txt")
    return CaseInfo(
        case_id=_as_int(row, "cid"),
        structure_type=_as_int(row, "st"),
        case_in_type=_as_int(row, "tid"),
        geometry_group_id=_as_int(row, "gid"),
        damage_variant=_as_int(row, "vid"),
        geometry_seed=_as_int(row, "gs"),
        damage_seed=_as_int(row, "ds"),
        load_seed=_as_int(row, "ls"),
        n_panels=_as_int(row, "npan"),
        n_levels=_as_int(row, "nlvl"),
        panel_length=float(row["panel"][0]),
        height=float(row["h"][0]),
        span=float(row["span"][0]),
        tower_base_width=float(row["bw"][0]),
        tower_taper=float(row["taper"][0]),
        n_nodes=_as_int(row, "nn"),
        n_elements=_as_int(row, "ne"),
        n_damage=_as_int(row, "nd"),
        n_loads=_as_int(row, "nl"),
        case_dir=case_dir.resolve(),
    )


def iter_case_dirs(dataset_root: str | Path) -> Iterable[Path]:
    root = Path(dataset_root)
    yield from sorted((p for p in root.glob("case_[0-9][0-9][0-9][0-9][0-9][0-9]") if p.is_dir()))


def scan_index(dataset_root: str | Path, require_complete: bool = True) -> list[CaseInfo]:
    records: list[CaseInfo] = []
    for case_dir in iter_case_dirs(dataset_root):
        missing = [name for name in REQUIRED_CASE_FILES if not (case_dir / name).is_file()]
        if missing:
            if require_complete:
                raise FileNotFoundError(f"{case_dir} is missing {missing}")
            continue
        records.append(read_case_info(case_dir))
    if not records:
        raise FileNotFoundError(f"No complete case directories found under {dataset_root}")
    ids = [r.case_id for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case_id values detected")
    return sorted(records, key=lambda item: item.case_id)


def index_by_id(records: Iterable[CaseInfo]) -> dict[int, CaseInfo]:
    return {record.case_id: record for record in records}


def healthy_case_map(records: Iterable[CaseInfo]) -> dict[tuple[int, int], CaseInfo]:
    result: dict[tuple[int, int], CaseInfo] = {}
    for record in records:
        if record.damage_variant == 1 and record.n_damage == 0:
            if record.group_key in result:
                raise ValueError(f"Multiple healthy cases for group {record.group_key}")
            result[record.group_key] = record
    return result


def load_case_arrays(record: CaseInfo, n_modes: int = 8) -> dict[str, dict[str, np.ndarray]]:
    arrays = {
        "nodes": read_whitespace_table(record.case_dir / "node_response.txt"),
        "elements": read_whitespace_table(record.case_dir / "element_response.txt"),
        "modal": read_whitespace_table(record.case_dir / "modal_summary.txt"),
        "damage": read_whitespace_table(record.case_dir / "damage_label.txt"),
    }
    if len(arrays["nodes"]["node_id"]) != record.n_nodes:
        raise ValueError(f"Node count mismatch in case {record.case_id}")
    if len(arrays["elements"]["element_id"]) != record.n_elements:
        raise ValueError(f"Element count mismatch in case {record.case_id}")
    mode_ids = arrays["modal"]["mode_id"].astype(np.int64)
    keep = mode_ids <= n_modes
    arrays["modal"] = {key: value[keep] for key, value in arrays["modal"].items()}
    if len(arrays["modal"]["frequency_hz"]) < n_modes:
        raise ValueError(f"Case {record.case_id} has fewer than {n_modes} modes")
    return arrays


def assert_same_geometry(reference: dict, current: dict, case_id: int) -> None:
    node_fields = ("node_id", "x", "z", "bc_ux", "bc_uz", "load_fx", "load_fz")
    edge_fields = ("element_id", "node_i", "node_j", "length")
    for field in node_fields:
        if not np.allclose(reference["nodes"][field], current["nodes"][field], rtol=1e-9, atol=1e-12):
            raise ValueError(f"Paired node field {field!r} differs in case {case_id}")
    for field in edge_fields:
        if not np.allclose(reference["elements"][field], current["elements"][field], rtol=1e-9, atol=1e-12):
            raise ValueError(f"Paired edge field {field!r} differs in case {case_id}")


