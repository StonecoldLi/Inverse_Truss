from __future__ import annotations

import unittest
import tempfile
import csv
from pathlib import Path

import numpy as np

from truss_inverse2.io import read_case_info
from truss_inverse2.metrics import quantiles, summarize_inverse
from truss_inverse2.splits import interpolation_split


ROOT = Path(__file__).resolve().parents[2] / "test_1" / "dataset_v2"


class CoreTests(unittest.TestCase):
    def test_distribution_metrics(self):
        probabilities = np.array([[0.9, 0.1], [0.1, 0.9]])
        result = summarize_inverse([{"probs": probabilities, "states": np.array([0, 1])}], [0, 0.5])
        self.assertAlmostEqual(result["damage_average_precision"], 1)
        self.assertAlmostEqual(result["damage_auroc"], 1)
        self.assertEqual(quantiles(probabilities, [0, 0.5]).shape, (2, 3))

    def test_group_split(self):
        records = [read_case_info(ROOT / f"case_{(1 + 48 * g + 6 * v):06d}")
                   for g in range(10) for v in range(8)]
        split = interpolation_split(records)
        group_sets = []
        by_id = {r.case_id: r.group_key for r in records}
        for partition in ("train", "val", "test"):
            group_sets.append({by_id[i] for i in split[partition]})
        self.assertFalse(group_sets[0] & group_sets[1])
        self.assertFalse(group_sets[0] & group_sets[2])
        self.assertFalse(group_sets[1] & group_sets[2])


try:
    import torch
    from truss_inverse2.dataset import FeatureConfig, TrussV2Dataset
    from truss_inverse2.losses import forward_loss, inverse_loss
    from truss_inverse2.models import build_model
    from truss_inverse2.surrogate_inversion import invert_with_surrogate
    from truss_inverse2.training import infer_dimensions, loader, save_checkpoint, load_checkpoint, fit
    from truss_inverse2.calibration import fit_temperature
    from truss_inverse2.cli.predict import write_distribution_csv
    HAS_PYG = True
except ImportError:
    HAS_PYG = False


@unittest.skipUnless(HAS_PYG, "PyG not available")
class ModelSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [read_case_info(ROOT / f"case_{i:06d}") for i in (1, 7)]

    def test_direct_models(self):
        dataset = TrussV2Dataset(self.records, [1, 7], FeatureConfig())
        batch = next(iter(loader(dataset, 2)))
        self.assertEqual(batch.member_attr.shape[1], 6)
        for name in ("distribution_gnn", "distribution_mlp"):
            model = build_model({"name": name, "hidden_dim": 32, "num_layers": 2, "heads": 4},
                                infer_dimensions(dataset[0]), dataset.config.states)
            result = model(batch)
            self.assertEqual(result["state_probs"].shape[1], 8)
            torch.testing.assert_close(result["state_probs"].sum(dim=1),
                                       torch.ones(batch.member_id.numel()))
            inverse_loss(result, batch, {})["loss"].backward()

    def test_forward_and_inversion(self):
        config = FeatureConfig(task="forward", include_displacements=False, include_frequencies=False)
        dataset = TrussV2Dataset(self.records, [1, 7], config)
        batch = next(iter(loader(dataset, 2)))
        model = build_model({"name": "forward_gnn", "hidden_dim": 32, "num_layers": 2, "heads": 4},
                            infer_dimensions(dataset[0]), config.states)
        forward_loss(model(batch), batch, {})["loss"].backward()
        single = dataset[1]
        single.batch = torch.zeros(single.num_nodes, dtype=torch.long)
        probabilities, _ = invert_with_surrogate(model, single, config.states, steps=2, restarts=1,
                                                 displacement_sigma=0.1, log_frequency_sigma=0.1)
        self.assertEqual(probabilities.shape, (single.member_id.numel(), 8))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)

    def test_checkpoint_roundtrip(self):
        dataset = TrussV2Dataset(self.records, [1, 7], FeatureConfig())
        dimensions = infer_dimensions(dataset[0])
        model_config = {"name": "distribution_mlp", "hidden_dim": 32}
        model = build_model(model_config, dimensions, dataset.config.states)
        config = {"features": dataset.config.to_dict(), "model": model_config}
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_path = Path(temporary) / "best.pt"
            save_checkpoint(checkpoint_path, model, config, dimensions, [], "example.json", temperature=1.2)
            loaded, metadata = load_checkpoint(checkpoint_path, torch.device("cpu"))
            self.assertAlmostEqual(metadata["temperature"], 1.2)
            self.assertEqual(len(list(loaded.parameters())), len(list(model.parameters())))

    def test_one_epoch_training_path(self):
        records = self.records + [read_case_info(ROOT / f"case_{i:06d}") for i in (49, 55)]
        config = FeatureConfig()
        train_set = TrussV2Dataset(records, [1, 7], config)
        val_set = TrussV2Dataset(records, [49, 55], config)
        model = build_model({"name": "distribution_mlp", "hidden_dim": 32},
                            infer_dimensions(train_set[0]), config.states)
        val_loader = loader(val_set, 2)
        model, history = fit(model, loader(train_set, 2), val_loader, "inverse",
                             {"epochs": 1, "learning_rate": 0.001}, {}, torch.device("cpu"))
        temperature, _ = fit_temperature(model, val_loader, torch.device("cpu"))
        self.assertEqual(len(history), 1)
        self.assertGreater(temperature, 0)

    def test_distribution_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.csv"
            write_distribution_csv(path, [17], [[0.2, 0.8]], [0, 0.5], [0.5])
            with path.open(encoding="utf-8", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["element_id"], "17")
            self.assertAlmostEqual(float(row["p_damage"]), 0.8)
            self.assertAlmostEqual(float(row["p_state_0.50"]), 0.8)


if __name__ == "__main__":
    unittest.main()
