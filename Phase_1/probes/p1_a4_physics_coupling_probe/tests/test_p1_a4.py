from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physics_loss_sanity import (
    A3, HERE, LIMIT, RESIDUALS, SparseTruss, apdl_archive, exact_response, exact_timing, gate, load_vector,
    planar_record, read_json, residuals, sha,
)
import physics_loss_sanity
from seal_extrapolation_geom import (
    ARCHIVES, BATCH_SIZE, CASES, EPOCHS, L0_RECORDS, MANIFEST, MAX_ARM_SECONDS, SEALED, verify_isolation,
)
from coupling_ablation_probe import (
    ARMS, COMBO, Graph, load_models, loss_for, setup, verify_freeze, with_damage,
)


@pytest.fixture(scope="module", autouse=True)
def locked_environment():
    setup()


@pytest.fixture(scope="module")
def partitions():
    verify_freeze()
    return read_json(L0_RECORDS), read_json(SEALED)


@pytest.mark.parametrize("which", ["2D", "3D-L0", "3D-L1"])
def test_exact_fe_residuals(which, partitions):
    l0, l1 = partitions
    record = {"2D": planar_record(), "3D-L0": l0[-1], "3D-L1": l1}[which]
    for f in (record, with_damage(record, 0, .17)):
        op = SparseTruss(f)
        force = load_vector(op, f, COMBO)
        exact = exact_response(op, force)
        assert all(v <= LIMIT for v in gate(op, force, exact).values())
        changed = {k: v.copy() for k, v in exact.items()}
        changed["reaction"][op.fixed[0]] += 1
        changed["axial"][0] += 1
        checks = residuals(op, force, changed, exact["axial"])
        assert checks["support_reaction"] > LIMIT and checks["axial_constitutive"] > LIMIT


def test_mapdl_reaction_archive():
    archive = apdl_archive()
    assert archive["checks"]["reaction"]["relative_l2"] <= 1e-6
    assert archive["timing"]["C06_single_solve_monitor_wall_s"] > 0


@pytest.mark.parametrize("arm", ARMS)
def test_trained_arm_load_homogeneity(arm, partitions):
    net = load_models()[arm]
    for record in (partitions[0][-1], partitions[1]):
        op = SparseTruss(record)
        graph = Graph.from_operator(op, "cpu", torch.float64)
        force = torch.from_numpy(load_vector(op, record, COMBO).reshape(1, -1, 3))
        d = torch.zeros((1, len(op.ends)), dtype=torch.float64)
        d[0, 0] = .16
        with torch.no_grad():
            for prediction, scaled, zero in zip(net(graph, force, d), net(graph, 2 * force, d),
                                                net(graph, torch.zeros_like(force), d), strict=True):
                torch.testing.assert_close(scaled, 2 * prediction, rtol=1e-12, atol=1e-12)
                assert torch.count_nonzero(zero) == 0


def test_sealed_geometry_and_cut(partitions):
    l0, sealed = partitions
    manifest = read_json(MANIFEST)
    assert sha(SEALED) == manifest["sha256"]
    assert sha(L0_RECORDS) == manifest["l0_manifest_sha256"]
    assert len(l0) == 24 and sum(r["split_role"] == "train" for r in l0) == 20
    assert sealed["split_role"] == "test"
    assert sealed["provenance"]["upper_mesh"] == [7, 5]
    assert sealed["provenance"]["support_layer"] == "lower"
    assert all(r["provenance"]["support_layer"] == "upper" for r in l0)
    assert min(sealed["provenance"]["plan_axes_m"]) > max(max(r["provenance"]["plan_axes_m"]) for r in l0)
    assert 280 <= len(sealed["model"]["members"]) <= 400
    actual = verify_isolation(sealed, l0, [read_json(A3 / f"{name}.json") for name in ARCHIVES])
    assert actual == manifest["train_validation_mothers"] + [manifest["sealed_mother"]] + manifest["excluded_archived_mothers"]


def test_arm2_sparse_action_and_reported_budget(partitions):
    op = SparseTruss(partitions[0][-1])
    graph = Graph.from_operator(op, "cpu", torch.float64)
    u = torch.arange(op.ndof, dtype=torch.float64).reshape(1, -1, 3) / op.ndof
    internal, n = graph.stiffness_action(u, graph.nominal_k)
    np.testing.assert_allclose(internal.numpy().ravel(), (op.k @ u.numpy().ravel()) / graph.reference_k.item(),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(n.numpy().ravel(), op.ea_over_l * (op.b @ u.numpy().ravel()) / graph.reference_k.item(),
                               rtol=1e-12, atol=1e-12)
    _, freeze = verify_freeze()
    assert len({item["parameters"] for item in freeze["arms"].values()}) == 1
    for item in freeze["arms"].values():
        assert 0 < item["training_wall_s"] <= item["end_to_end_s"] <= MAX_ARM_SECONDS
        assert [row["updates"] for row in item["epochs"]] == [20 * CASES["train"] // BATCH_SIZE] * EPOCHS
        assert item["cuda_peak_allocated_bytes"] > 0
    metrics = read_json(HERE / "metrics.json")
    assert metrics["method"]["arm2_exact_inner_solve"] is False
    assert metrics["method"]["arm2_factorization_count"] == 0
    for group in metrics["scores"].values():
        assert all(group["Exact-FE"]["residual_max"][key] <= LIMIT for key in RESIDUALS)
    for group in metrics["timings"].values():
        assert group["Exact-FE"]["median"]["decomposition_s"] > 0
        assert group["Arm-2"]["median"]["physics_s"] > 0
        assert group["Arm-2"]["median"]["backward_s"] > 0


def test_gate_and_timing_use_different_recovery_paths(monkeypatch):
    calls = []
    original = SparseTruss.response

    def count_response(op, *args):
        calls.append("solver_recovery")
        return original(op, *args)

    def reject_extra_recovery(*args):
        pytest.fail("Independent verification leaked into the Exact-FE timing path")

    monkeypatch.setattr(SparseTruss, "response", count_response)
    monkeypatch.setattr(physics_loss_sanity, "independent_recovery", reject_extra_recovery)
    assert len(exact_timing(planar_record(), COMBO, repeat=2)) == 2
    assert len(calls) == 5


def test_arm1_zero_load_training_loss_and_gradients(partitions):
    net = load_models()["Arm-1"].requires_grad_(True).train()
    op = SparseTruss(partitions[0][-1])
    graph = Graph.from_operator(op, "cpu", torch.float64)
    loaded_force = load_vector(op, partitions[0][-1], COMBO)
    exact = exact_response(op, loaded_force)
    force = torch.from_numpy(np.stack((np.zeros_like(loaded_force), loaded_force)).reshape(2, -1, 3))
    d = torch.zeros((2, len(op.ends)), dtype=torch.float64, requires_grad=True)
    labels = tuple(torch.from_numpy(np.stack((np.zeros_like(y), y)).reshape(shape)) for y, shape in
                   zip(exact.values(), ((2, -1, 3), (2, -1), (2, -1, 3)), strict=True))
    zero = loss_for(net, graph, force[:1], d[:1], [y[:1] for y in labels])
    loaded = loss_for(net, graph, force[1:], d[1:], [y[1:] for y in labels])
    mixed = loss_for(net, graph, force, d, labels)
    assert zero.item() == 0 and torch.isfinite(mixed)
    torch.testing.assert_close(mixed, loaded / 2, rtol=1e-12, atol=1e-12)
    gradients = torch.autograd.grad(mixed, (*net.parameters(), d))
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert torch.count_nonzero(gradients[-1][0]) == 0


def test_gradient_eligibility_uses_raw_displacements():
    metrics = read_json(HERE / "metrics.json")
    for mothers in metrics["single_member_gradients"].values():
        for points in mothers.values():
            for arms in points.values():
                reference = arms["Exact-FE"]
                increment = np.array(reference["fe_displacement_change_l2_m"])
                floor = reference["floor_displacement_m"]
                eligible = increment > floor
                assert max(reference["fe_endpoint_audit_absolute_m"]) < 1e-12
                for row in arms.values():
                    assert row["fe_below_floor"] == int((~eligible).sum())
                    assert all(value is None for value, valid in zip(
                        row["amplitude_ratio_nn_over_fe"], eligible, strict=True) if not valid)
    l1 = metrics["gradient_summary"]["L1"]["Arm-1"]["interior_0.10_central"]
    assert l1["cosine"]["n"] == 280 and l1["fe_below_floor"] == 14
