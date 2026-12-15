from pathlib import Path

import pytest

from truss_inverse.io import load_case_arrays, scan_index
from truss_inverse.splits import interpolation_split


DATASET = Path(__file__).parents[2] / "test_3" / "dataset"


def test_scan_and_first_case_contract():
    records = scan_index(DATASET)
    assert len(records) == 6000
    first = records[0]
    arrays = load_case_arrays(first)
    assert len(arrays["nodes"]["node_id"]) == first.n_nodes
    assert len(arrays["elements"]["element_id"]) == first.n_elements
    assert len(arrays["modal"]["frequency_hz"]) == 8


def test_grouped_split_has_no_geometry_leakage():
    records = scan_index(DATASET)
    split = interpolation_split(records)
    by_id = {record.case_id: record for record in records}
    group_sets = {
        name: {by_id[case_id].group_key for case_id in split[name]}
        for name in ("train", "val", "test")
    }
    assert group_sets["train"].isdisjoint(group_sets["val"])
    assert group_sets["train"].isdisjoint(group_sets["test"])
    assert group_sets["val"].isdisjoint(group_sets["test"])


def test_pyg_forward_smoke():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.loader import DataLoader

    from truss_inverse.dataset import FeatureConfig, TrussGraphDataset
    from truss_inverse.models import EdgeDamageGNN, ForwardSurrogate

    records = scan_index(DATASET)
    case_ids = [record.case_id for record in records[:2]]
    inverse_dataset = TrussGraphDataset(
        records, case_ids, FeatureConfig(task="inverse", inverse_mode="paired")
    )
    batch = next(iter(DataLoader(inverse_dataset, batch_size=2)))
    model = EdgeDamageGNN(
        node_dim=batch.x.shape[1],
        edge_dim=batch.edge_attr.shape[1],
        global_dim=batch.global_features.shape[1],
        hidden_dim=32,
        num_layers=2,
        heads=4,
    )
    output = model(batch)
    assert output["damage_ratio"].shape == batch.y_damage.shape

    forward_dataset = TrussGraphDataset(records, case_ids, FeatureConfig(task="forward"))
    batch = next(iter(DataLoader(forward_dataset, batch_size=2)))
    model = ForwardSurrogate(
        node_dim=batch.x.shape[1],
        edge_dim=batch.edge_attr.shape[1],
        global_dim=batch.global_features.shape[1],
        n_modes=8,
        hidden_dim=32,
        num_layers=2,
        heads=4,
    )
    output = model(batch)
    assert output["displacement"].shape == batch.y_disp.shape
    assert output["log_frequency"].shape == batch.y_freq.shape

