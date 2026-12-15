from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import torch
from torch_geometric.data import Data, Dataset

from .constants import DEFAULT_STATES
from .io import CaseInfo, assert_same_geometry, healthy_case_map, index_by_id, load_case_arrays


@dataclass
class FeatureConfig:
    task: str = "inverse"  # inverse or forward
    include_displacements: bool = True
    include_frequencies: bool = True
    n_modes: int = 8
    density: float = 7850.0
    states: tuple[float, ...] = DEFAULT_STATES
    sensor_fraction_min: float = 1.0
    sensor_fraction_max: float = 1.0
    sensor_seed: int = 20260915
    displacement_noise_std: float = 0.0
    frequency_noise_std: float = 0.0
    verify_pairs: bool = True
    cache_in_memory: bool = False

    def __post_init__(self) -> None:
        self.states = tuple(float(x) for x in self.states)
        if self.task not in {"inverse", "forward"}:
            raise ValueError("task must be inverse or forward")
        if len(self.states) < 2 or self.states[0] != 0 or any(
            a >= b for a, b in zip(self.states, self.states[1:])
        ):
            raise ValueError("states must be strictly increasing and begin at zero")
        if self.task == "inverse" and not (self.include_displacements or self.include_frequencies):
            raise ValueError("inverse model needs displacement or frequency observations")
        if not 0 < self.sensor_fraction_min <= self.sensor_fraction_max <= 1:
            raise ValueError("invalid sensor fraction range")
        if self.n_modes < 1 or self.displacement_noise_std < 0 or self.frequency_noise_std < 0:
            raise ValueError("invalid mode count or noise level")

    @classmethod
    def from_dict(cls, values: dict) -> "FeatureConfig":
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)


def tensor(values, dtype=torch.float32):
    return torch.as_tensor(np.asarray(values).copy(), dtype=dtype)


class TrussV2Dataset(Dataset):
    """One case is one graph; geometry-group healthy case is the inverse reference.

    The inverse input deliberately excludes current area, modulus, damage ratio,
    axial force, and label files. Those would reveal the simulated target.
    """

    def __init__(self, records: Sequence[CaseInfo], case_ids: Sequence[int], config: FeatureConfig):
        super().__init__()
        self.config = config
        self.by_id = index_by_id(records)
        self.healthy = healthy_case_map(records)
        self.records = [self.by_id[int(i)] for i in case_ids]
        self._cache: dict[int, Data] = {}
        self._healthy_arrays: dict[int, dict] = {}
        missing = {r.group_key for r in self.records} - set(self.healthy)
        if missing:
            raise ValueError(f"missing healthy reference for groups: {sorted(missing)[:5]}")

    def len(self):
        return len(self.records)

    def _sensor_mask(self, record: CaseInfo, bc: np.ndarray):
        cfg = self.config
        if cfg.sensor_fraction_min == cfg.sensor_fraction_max == 1:
            return np.ones(record.n_nodes, dtype=bool)
        rng = np.random.default_rng(cfg.sensor_seed + 104729 * record.case_id)
        fraction = rng.uniform(cfg.sensor_fraction_min, cfg.sensor_fraction_max)
        candidates = np.flatnonzero(np.any(bc < 0.5, axis=1))
        count = min(len(candidates), max(1, round(fraction * len(candidates))))
        mask = np.zeros(record.n_nodes, dtype=bool)
        mask[rng.choice(candidates, size=count, replace=False)] = True
        return mask

    @staticmethod
    def _noise(values, std, rng):
        if std == 0:
            return values
        scale = max(float(np.sqrt(np.mean(values ** 2))), 1e-12)
        return values + rng.normal(0, std * scale, size=values.shape)

    def get(self, idx):
        if idx in self._cache:
            return self._cache[idx]
        record = self.records[idx]
        cfg = self.config
        current = load_case_arrays(record, cfg.n_modes)
        healthy_record = self.healthy[record.group_key]
        if healthy_record.case_id == record.case_id:
            healthy = current
        elif healthy_record.case_id in self._healthy_arrays:
            healthy = self._healthy_arrays[healthy_record.case_id]
        else:
            healthy = load_case_arrays(healthy_record, cfg.n_modes)
            if cfg.cache_in_memory:
                self._healthy_arrays[healthy_record.case_id] = healthy
        if cfg.verify_pairs:
            assert_same_geometry(healthy, current, record.case_id)

        nodes = current["nodes"]
        elements = current["elements"]
        node_ids = nodes["node_id"].astype(int)
        node_rows = {int(k): i for i, k in enumerate(node_ids)}
        pairs = np.column_stack((
            [node_rows[int(k)] for k in elements["node_i"]],
            [node_rows[int(k)] for k in elements["node_j"]],
        )).astype(np.int64)
        coords = np.column_stack((nodes["x"], nodes["z"]))
        extent = np.ptp(coords, axis=0)
        length_scale = max(float(extent.max()), 1e-12)
        pos = (coords - (coords.max(axis=0) + coords.min(axis=0)) / 2) / length_scale
        bc = np.column_stack((nodes["bc_ux"], nodes["bc_uz"]))
        loads = np.column_stack((nodes["load_fx"], nodes["load_fz"]))
        load_scale = max(float(np.abs(loads).max()), 1e-12)
        e_ref = float(np.median(healthy["elements"]["E"]))
        a_ref = float(np.median(healthy["elements"]["area"]))
        displacement_scale = load_scale * length_scale / max(e_ref * a_ref, 1e-30)
        current_u = np.column_stack((nodes["disp_ux"], nodes["disp_uz"])) / displacement_scale
        healthy_u = np.column_stack((healthy["nodes"]["disp_ux"], healthy["nodes"]["disp_uz"])) / displacement_scale
        rng = np.random.default_rng(cfg.sensor_seed + 130363 * record.case_id)
        observed_current_u = self._noise(current_u, cfg.displacement_noise_std, rng)
        observed_healthy_u = self._noise(healthy_u, cfg.displacement_noise_std, rng)
        sensor_mask = self._sensor_mask(record, bc)

        node_features = [pos, bc, loads / load_scale]
        if cfg.task == "forward":
            # per-node incident-damage aggregation: the no-message-passing
            # baseline and the GNN node encoder need damage awareness in node
            # features (damage is the forward-task input variable; incident
            # member damage is deploy-known). stage-4 fix #3, 2026-11-01.
            damage = elements["damage_ratio"].astype(np.float32)
            incident_mean = np.zeros(len(pos), dtype=np.float32)
            incident_max = np.zeros(len(pos), dtype=np.float32)
            np.add.at(incident_mean, pairs[:, 0], damage)
            np.add.at(incident_mean, pairs[:, 1], damage)
            counts = np.zeros(len(pos), dtype=np.float32)
            np.add.at(counts, pairs[:, 0], 1.0)
            np.add.at(counts, pairs[:, 1], 1.0)
            incident_mean = incident_mean / np.maximum(counts, 1.0)
            np.maximum.at(incident_max, pairs[:, 0], damage)
            np.maximum.at(incident_max, pairs[:, 1], damage)
            node_features += [incident_mean[:, None], incident_max[:, None]]
        if cfg.task == "inverse" and cfg.include_displacements:
            mask = sensor_mask[:, None]
            node_features += [observed_healthy_u * mask,
                              (observed_current_u - observed_healthy_u) * mask,
                              observed_current_u * mask, mask.astype(float)]
        x = np.concatenate(node_features, axis=1).astype(np.float32)

        vec = coords[pairs[:, 1]] - coords[pairs[:, 0]]
        lengths = np.maximum(np.linalg.norm(vec, axis=1), 1e-12)
        direction = vec / lengths[:, None]
        geometry = np.column_stack((lengths / length_scale, direction))
        damage = elements["damage_ratio"].astype(np.float32)
        if cfg.task == "forward":
            member_attr = np.column_stack((geometry, damage)).astype(np.float32)
        else:
            # Measured axial response is usable only where both endpoints are sensors.
            # Frequency-only ablations must not receive displacement-derived edge values.
            if cfg.include_displacements:
                axial_h = ((observed_healthy_u[pairs[:, 1]] - observed_healthy_u[pairs[:, 0]])
                           * direction).sum(axis=1) / (lengths / length_scale)
                axial_delta = (((observed_current_u - observed_healthy_u)[pairs[:, 1]]
                                - (observed_current_u - observed_healthy_u)[pairs[:, 0]])
                               * direction).sum(axis=1) / (lengths / length_scale)
                both_seen = sensor_mask[pairs[:, 0]] & sensor_mask[pairs[:, 1]]
            else:
                axial_h = np.zeros(len(pairs))
                axial_delta = np.zeros(len(pairs))
                both_seen = np.zeros(len(pairs), dtype=bool)
            member_attr = np.column_stack((geometry, axial_h * both_seen,
                                           axial_delta * both_seen, both_seen)).astype(np.float32)
        reverse_attr = member_attr.copy()
        reverse_attr[:, 1:3] *= -1
        edge_index = np.concatenate((pairs.T, pairs[:, ::-1].T), axis=1)
        edge_attr = np.concatenate((member_attr, reverse_attr), axis=0)

        current_freq = current["modal"]["frequency_hz"][:cfg.n_modes]
        healthy_freq = healthy["modal"]["frequency_hz"][:cfg.n_modes]
        observed_current_freq = current_freq * np.exp(rng.normal(0, cfg.frequency_noise_std, current_freq.shape))
        observed_healthy_freq = healthy_freq * np.exp(rng.normal(0, cfg.frequency_noise_std, healthy_freq.shape))
        freq_factor = length_scale * np.sqrt(cfg.density / max(e_ref, 1e-30))
        descriptor = np.array((np.log1p(record.n_nodes), np.log1p(record.n_elements),
                               extent[0] / length_scale, extent[1] / length_scale), dtype=np.float32)
        global_parts = [descriptor]
        if cfg.task == "inverse" and cfg.include_frequencies:
            global_parts += [np.log(np.maximum(observed_healthy_freq * freq_factor, 1e-12)),
                             np.log(np.maximum(observed_current_freq / observed_healthy_freq, 1e-12))]
        if cfg.task == "forward":
            # damage summary + damage-weighted geometric moments for the
            # frequency head: pooled node features cannot resolve member
            # identity, so per-member frequency-shift direction needs a
            # member-aware damage representation (stage-4 sensitivity gate
            # fix #2, 2026-11-01). All inputs deploy-known (damage is the
            # forward-task input variable).
            d_mean = float(damage.mean())
            d_max = float(damage.max())
            d_count = float((damage > 0).sum())
            weights = damage / max(d_count, 1.0)
            member_feats = np.column_stack([
                lengths / length_scale, direction,
                pos[pairs[:, 0]], pos[pairs[:, 1]],
            ])  # (n_members, 7)
            moments = (weights[:, None] * member_feats).sum(axis=0)
            global_parts += [np.asarray([d_mean, d_max, d_count], dtype=np.float32),
                             moments.astype(np.float32)]
        global_features = np.concatenate(global_parts).astype(np.float32)
        states = np.asarray(cfg.states)
        state_error = np.abs(damage[:, None] - states[None, :])
        y_state = state_error.argmin(axis=1)
        if np.any(state_error.min(axis=1) > 1e-4):
            raise ValueError(f"case {record.case_id}: damage ratio outside configured states")
        data = Data(
            x=tensor(x), pos=tensor(pos), edge_index=tensor(edge_index, torch.long),
            edge_attr=tensor(edge_attr), member_index=tensor(pairs.T, torch.long),
            member_attr=tensor(member_attr), member_id=tensor(elements["element_id"], torch.long),
            global_features=tensor(global_features[None, :]),
            sensor_mask=tensor(sensor_mask, torch.bool), free_dof=tensor(1 - bc),
            y_state=tensor(y_state, torch.long), y_damage=tensor(damage),
            y_disp=tensor(current_u),
            y_freq=tensor(np.log(np.maximum(current_freq * freq_factor, 1e-12))[None, :]),
            case_id=torch.tensor([record.case_id]), health_case_id=torch.tensor([healthy_record.case_id]),
            structure_type=torch.tensor([record.structure_type]),
            geometry_group_id=torch.tensor([record.geometry_group_id]),
            displacement_scale=torch.tensor([displacement_scale], dtype=torch.float32),
        )
        if cfg.cache_in_memory:
            self._cache[idx] = data
        return data
