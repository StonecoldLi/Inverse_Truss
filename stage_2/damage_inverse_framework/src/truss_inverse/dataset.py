from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data, Dataset

from .io import (
    CaseInfo,
    assert_same_geometry,
    healthy_case_map,
    index_by_id,
    load_case_arrays,
)


@dataclass
class FeatureConfig:
    task: str = "inverse"
    inverse_mode: str = "paired"
    include_loads: bool = True
    include_displacements: bool = True
    include_frequencies: bool = True
    n_modes: int = 8
    density: float = 7850.0
    sensor_fraction_min: float = 1.0
    sensor_fraction_max: float = 1.0
    sensor_seed: int = 20260915
    displacement_noise_std: float = 0.0
    frequency_noise_std: float = 0.0
    verify_pairs: bool = True
    cache_in_memory: bool = True

    def validate(self) -> None:
        if self.task not in {"inverse", "forward"}:
            raise ValueError("task must be 'inverse' or 'forward'")
        if self.inverse_mode not in {"paired", "absolute"}:
            raise ValueError("inverse_mode must be 'paired' or 'absolute'")
        if not 0 < self.sensor_fraction_min <= self.sensor_fraction_max <= 1:
            raise ValueError("sensor fractions must satisfy 0 < min <= max <= 1")
        if self.n_modes < 1:
            raise ValueError("n_modes must be positive")
        if self.displacement_noise_std < 0 or self.frequency_noise_std < 0:
            raise ValueError("noise standard deviations cannot be negative")
        if self.task == "inverse" and not (
            self.include_displacements or self.include_frequencies
        ):
            raise ValueError("An inverse model needs displacement and/or frequency observations")

    @classmethod
    def from_dict(cls, values: dict) -> "FeatureConfig":
        config = cls(**values)
        config.validate()
        return config

    def to_dict(self) -> dict:
        return asdict(self)


def _tensor(values: np.ndarray | Sequence, dtype: torch.dtype = torch.float32) -> Tensor:
    return torch.as_tensor(np.asarray(values).copy(), dtype=dtype)


class TrussGraphDataset(Dataset):
    """Lazily convert each ANSYS case to a node/physical-member graph."""

    def __init__(
        self,
        records: Sequence[CaseInfo],
        case_ids: Sequence[int],
        feature_config: FeatureConfig,
    ) -> None:
        super().__init__()
        feature_config.validate()
        self.feature_config = feature_config
        self.records_by_id = index_by_id(records)
        self.health_by_group = healthy_case_map(records)
        self.records = [self.records_by_id[int(case_id)] for case_id in case_ids]
        self._graph_cache: dict[int, Data] = {}
        self._health_array_cache: dict[int, dict] = {}
        if feature_config.task == "inverse" and feature_config.inverse_mode == "paired":
            missing = sorted({r.group_key for r in self.records} - set(self.health_by_group))
            if missing:
                raise ValueError(f"Missing healthy references for groups: {missing[:5]}")

    def len(self) -> int:
        return len(self.records)

    def get(self, idx: int) -> Data:
        if idx in self._graph_cache:
            return self._graph_cache[idx]
        record = self.records[idx]
        cfg = self.feature_config
        current = load_case_arrays(record, cfg.n_modes)
        use_health_reference = cfg.task == "inverse" and cfg.inverse_mode == "paired"
        health_record = self.health_by_group[record.group_key] if use_health_reference else record
        if health_record.case_id == record.case_id:
            health = current
        elif health_record.case_id in self._health_array_cache:
            health = self._health_array_cache[health_record.case_id]
        else:
            health = load_case_arrays(health_record, cfg.n_modes)
            if cfg.cache_in_memory:
                self._health_array_cache[health_record.case_id] = health
        if cfg.task == "inverse" and cfg.inverse_mode == "paired" and cfg.verify_pairs:
            assert_same_geometry(health, current, record.case_id)

        nodes = current["nodes"]
        elements = current["elements"]
        node_ids = nodes["node_id"].astype(np.int64)
        id_to_row = {int(node_id): i for i, node_id in enumerate(node_ids)}
        pairs = np.column_stack(
            [
                [id_to_row[int(value)] for value in elements["node_i"]],
                [id_to_row[int(value)] for value in elements["node_j"]],
            ]
        ).astype(np.int64)

        coords = np.column_stack([nodes["x"], nodes["z"]])
        extent = np.ptp(coords, axis=0)
        length_scale = float(max(extent.max(), 1e-12))
        center = 0.5 * (coords.min(axis=0) + coords.max(axis=0))
        pos = (coords - center) / length_scale

        bc = np.column_stack([nodes["bc_ux"], nodes["bc_uz"]])
        loads = np.column_stack([nodes["load_fx"], nodes["load_fz"]])
        load_scale = float(max(np.abs(loads).max(), 1e-12))

        h_elements = health["elements"]
        e_ref = float(np.median(h_elements["E"]))
        a_ref = float(np.median(h_elements["area"]))
        displacement_scale = load_scale * length_scale / max(e_ref * a_ref, 1e-30)

        node_features = [pos, bc]
        if cfg.include_loads:
            node_features.append(loads / load_scale)

        sensor_mask = self._sensor_mask(record, bc)
        current_u = np.column_stack([nodes["disp_ux"], nodes["disp_uz"]]) / displacement_scale
        health_u = np.column_stack(
            [health["nodes"]["disp_ux"], health["nodes"]["disp_uz"]]
        ) / displacement_scale
        rng = np.random.default_rng(cfg.sensor_seed + 130363 * record.case_id)
        current_u_observed = self._add_relative_noise(
            current_u, cfg.displacement_noise_std, rng
        )
        health_u_observed = self._add_relative_noise(
            health_u, cfg.displacement_noise_std, rng
        )

        if cfg.task == "inverse" and cfg.include_displacements:
            mask_col = sensor_mask[:, None]
            if cfg.inverse_mode == "paired":
                delta_u = current_u_observed - health_u_observed
                node_features.extend(
                    [
                        health_u_observed * mask_col,
                        delta_u * mask_col,
                        current_u_observed * mask_col,
                        mask_col,
                    ]
                )
            else:
                node_features.extend([current_u_observed * mask_col, mask_col])

        x = np.concatenate(node_features, axis=1).astype(np.float32)

        delta = coords[pairs[:, 1]] - coords[pairs[:, 0]]
        member_length = np.maximum(np.linalg.norm(delta, axis=1), 1e-12)
        member_attr = np.column_stack(
            [member_length / length_scale, delta[:, 0] / member_length, delta[:, 1] / member_length]
        ).astype(np.float32)

        damage_ratio = elements["damage_ratio"].astype(np.float32)
        if cfg.task == "forward":
            member_attr = np.column_stack([member_attr, damage_ratio]).astype(np.float32)

        edge_index_np = np.concatenate([pairs.T, pairs[:, ::-1].T], axis=1)
        edge_attr_np = np.concatenate([member_attr, member_attr], axis=0)

        descriptor = np.asarray(
            [
                np.log1p(record.n_nodes),
                np.log1p(record.n_elements),
                extent[0] / length_scale,
                extent[1] / length_scale,
            ],
            dtype=np.float32,
        )
        current_freq = current["modal"]["frequency_hz"][: cfg.n_modes]
        health_freq = health["modal"]["frequency_hz"][: cfg.n_modes]
        current_freq_observed = current_freq * np.exp(
            rng.normal(0.0, cfg.frequency_noise_std, size=current_freq.shape)
        )
        health_freq_observed = health_freq * np.exp(
            rng.normal(0.0, cfg.frequency_noise_std, size=health_freq.shape)
        )
        freq_factor = length_scale * np.sqrt(cfg.density / max(e_ref, 1e-30))
        current_log_freq = np.log(np.maximum(current_freq * freq_factor, 1e-12)).astype(np.float32)
        observed_log_freq = np.log(
            np.maximum(current_freq_observed * freq_factor, 1e-12)
        ).astype(np.float32)
        health_log_freq = np.log(
            np.maximum(health_freq_observed * freq_factor, 1e-12)
        ).astype(np.float32)

        global_parts = [descriptor]
        if cfg.task == "inverse" and cfg.include_frequencies:
            if cfg.inverse_mode == "paired":
                global_parts.extend(
                    [
                        health_log_freq,
                        np.log(np.maximum(current_freq_observed / health_freq_observed, 1e-12)),
                    ]
                )
            else:
                global_parts.append(observed_log_freq)
        global_features = np.concatenate(global_parts).astype(np.float32)

        free_dof = 1.0 - bc.astype(np.float32)
        data = Data(
            x=_tensor(x),
            pos=_tensor(pos),
            edge_index=_tensor(edge_index_np, torch.long),
            edge_attr=_tensor(edge_attr_np),
            member_index=_tensor(pairs.T, torch.long),
            member_attr=_tensor(member_attr),
            member_id=_tensor(elements["element_id"], torch.long),
            y_damage=_tensor(damage_ratio),
            y_damage_binary=_tensor(damage_ratio > 0),
            sensor_mask=_tensor(sensor_mask, torch.bool),
            free_dof=_tensor(free_dof),
            global_features=_tensor(global_features[None, :]),
            y_disp=_tensor(current_u),
            y_freq=_tensor(current_log_freq[None, :]),
            case_id=torch.tensor([record.case_id], dtype=torch.long),
            health_case_id=torch.tensor([health_record.case_id], dtype=torch.long),
            structure_type=torch.tensor([record.structure_type], dtype=torch.long),
            geometry_group_id=torch.tensor([record.geometry_group_id], dtype=torch.long),
            damage_variant=torch.tensor([record.damage_variant], dtype=torch.long),
            length_scale=torch.tensor([length_scale], dtype=torch.float32),
            load_scale=torch.tensor([load_scale], dtype=torch.float32),
            displacement_scale=torch.tensor([displacement_scale], dtype=torch.float32),
            e_ref=torch.tensor([e_ref], dtype=torch.float32),
            a_ref=torch.tensor([a_ref], dtype=torch.float32),
        )
        if cfg.cache_in_memory:
            self._graph_cache[idx] = data
        return data

    def _sensor_mask(self, record: CaseInfo, bc: np.ndarray) -> np.ndarray:
        cfg = self.feature_config
        if cfg.sensor_fraction_min == cfg.sensor_fraction_max == 1.0:
            return np.ones(record.n_nodes, dtype=bool)
        rng = np.random.default_rng(cfg.sensor_seed + 104729 * record.case_id)
        fraction = rng.uniform(cfg.sensor_fraction_min, cfg.sensor_fraction_max)
        candidates = np.flatnonzero(np.any(bc < 0.5, axis=1))
        count = min(len(candidates), max(2, int(round(fraction * len(candidates)))))
        selected = rng.choice(candidates, size=count, replace=False)
        mask = np.zeros(record.n_nodes, dtype=bool)
        mask[selected] = True
        return mask

    @staticmethod
    def _add_relative_noise(values: np.ndarray, noise_std: float, rng) -> np.ndarray:
        if noise_std == 0:
            return values
        scale = max(float(np.sqrt(np.mean(values**2))), 1e-12)
        return values + rng.normal(0.0, noise_std * scale, size=values.shape)
