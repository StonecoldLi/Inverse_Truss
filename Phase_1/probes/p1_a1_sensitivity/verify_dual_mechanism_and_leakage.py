"""Verify the dual-mechanism converter and frozen-split leakage diagnostics."""
from __future__ import annotations

from collections import Counter
import json
import os
import platform
import sys
from time import perf_counter

import numpy as np
import torch
from torch_geometric.data import Batch

from dual_mechanism_codec import (
    AREA, MODULUS, FRAMEWORK, PROBE, RAW, ROOT, STAGE, USRP, TrussOperators, convert_neutral,
    decode_record, differentiable_eigenvalues, digest, load_json, modal_derivative, modes,
    modulus_replay_tables, parameter_factors, principal_angles, read_losses,
)
from truss_inverse2.dataset import FeatureConfig
from truss_inverse2.io import index_by_id, iter_case_dirs, read_case_info, read_whitespace_table
from truss_inverse2.training import load_checkpoint
from usrp_inverse_dataset import UsrpV2Dataset
from verify_sensitivity_clean import (
    FORWARD_CHECKPOINT, HISTORY_GROUPS, HISTORY_SEED, PIPELINE_CASES, graph_parts,
    read_record, run_sensitivity,
)

LEAKAGE_SEED = 20261130
INVERSE_CHECKPOINT = FRAMEWORK / "runs/usrp_repro/usrp_gnn/best.pt"
INTERPOLATION = FRAMEWORK / "splits/interpolation.json"
PROBE30 = STAGE / "stage5_usrp_inverse/splits/probe30_interpolation.json"
GENERATOR = STAGE / "Truss_GNN_Dataset_Generator_Enhanced_v2.inp"
MODAL_STEP = 1e-5
MODAL_GAP = 1e-5


def modal_check(operators, damage, member, mechanism):
    """Compare analytic Hellmann–Feynman, Torch autograd and central differences."""
    def factors(d):
        intact = np.ones_like(d)
        return (1 - d, intact) if mechanism == AREA else (intact, 1 - d)

    k, m = operators.matrices(*factors(damage))
    eigenvalues, basis = modes(k, m)
    dk = -operators.element_k[member]
    dm = -operators.element_m[member] if mechanism == AREA else np.zeros_like(m)
    derivative = modal_derivative(eigenvalues, basis, dk, dm)
    offset = MODAL_STEP * np.eye(len(damage))[member]
    lp, bp = modes(*operators.matrices(*factors(damage + offset)))
    lm, bm = modes(*operators.matrices(*factors(damage - offset)))
    direct_central = (lp - lm) / (2 * MODAL_STEP)

    d = torch.tensor(damage, dtype=torch.float64, requires_grad=True)
    autograd_eigenvalues = differentiable_eigenvalues(*operators.modal_tensors(d, mechanism))
    eigen_jacobian = torch.autograd.functional.jacobian(
        lambda parameters: differentiable_eigenvalues(*operators.modal_tensors(parameters, mechanism))[:8], d,
    )[:, member].numpy()
    np.testing.assert_allclose(autograd_eigenvalues.detach().numpy(), eigenvalues, rtol=1e-10, atol=1e-7)
    np.testing.assert_allclose(basis.T @ m @ basis, np.eye(len(eigenvalues)), atol=1e-12, rtol=0)
    pairs = np.flatnonzero(np.diff(eigenvalues) <= MODAL_GAP * np.maximum(eigenvalues[1:], 1))
    clusters = np.split(np.arange(len(eigenvalues)),
                        np.setdiff1d(np.arange(1, len(eigenvalues)), pairs + 1))
    single = []
    clustered = []
    for cluster in clusters:
        if cluster[0] >= 8:
            break
        if len(cluster) > 1:
            clustered.append({
                "modes_one_based": (cluster + 1).tolist(),
                "eigenvalues": eigenvalues[cluster].tolist(),
                "plus_vs_center_angles_rad": principal_angles(basis[:, cluster], bp[:, cluster], m).tolist(),
                "minus_vs_center_angles_rad": principal_angles(basis[:, cluster], bm[:, cluster], m).tolist(),
                "plus_vs_minus_angles_rad": principal_angles(bp[:, cluster], bm[:, cluster], m).tolist(),
            })
            continue
        i = cluster[0]
        phi = basis[:, i]
        # Recover each eigenvalue shift from the independently solved perturbed
        # eigenvectors. Premultiply K(t)φ(t)=λ(t)M(t)φ(t) by the center mode to
        # avoid subtracting nearly equal O(λ) eigenvalues in the central stencil.
        perturbation = dk - eigenvalues[i] * dm
        plus_shift_over_step = phi @ perturbation @ bp[:, i] / (phi @ (m + MODAL_STEP * dm) @ bp[:, i])
        minus_shift_over_step = phi @ perturbation @ bm[:, i] / (phi @ (m - MODAL_STEP * dm) @ bm[:, i])
        fd = (plus_shift_over_step + minus_shift_over_step) / 2
        # Numerical resolution for effectively zero eigenvalue derivatives.
        absolute_floor = 32 * np.finfo(float).eps * max(np.linalg.norm(eigenvalues, ord=np.inf), 1) / MODAL_STEP
        measurable = abs(derivative[i]) > absolute_floor
        single.append({
            "mode_one_based": int(i + 1), "lambda_rad2_s2": float(eigenvalues[i]),
            "closed_form": float(derivative[i]), "autograd": float(eigen_jacobian[i]),
            "central_difference": float(fd), "naive_eigenvalue_subtraction_fd": float(direct_central[i]),
            "absolute_error": float(abs(fd - derivative[i])),
            "relative_error_fd": float(abs(fd - derivative[i]) / abs(derivative[i])) if measurable else None,
            "relative_error_autograd": float(abs(eigen_jacobian[i] - derivative[i]) / abs(derivative[i])) if measurable else None,
            "effective_zero_absolute_floor": float(absolute_floor),
            "mass_term": float(-eigenvalues[i] * (basis[:, i] @ dm @ basis[:, i])),
        })
    return {"mechanism": mechanism, "single_modes": single, "clusters": clustered}


def near_repeat_fixture():
    # Three free x DOFs. Equal projected stiffness and equal member mass on
    # inter-node bars give a two-dimensional contrast subspace. A small support
    # stiffness mismatch splits this pair, and the test perturbation rotates it.
    joints = np.array([[0., 0.], [1., 1.], [2., 0.]])
    coords = np.concatenate((joints, joints - [0.5, 0.]))
    pairs = np.array([[0, 3], [1, 4], [2, 5], [0, 1], [1, 2], [0, 2]])
    vectors = coords[pairs[:, 1]] - coords[pairs[:, 0]]
    lengths = np.linalg.norm(vectors, axis=1)
    area = 3e-4 / lengths
    modulus = 2.1e11 * lengths / (area * (vectors[:, 0] / lengths) ** 2) * 3e-4
    modulus[0] *= (1 + 2e-7) / 0.9
    operators = TrussOperators(
        coords, pairs, lengths, area, modulus, 7850.,
        np.array([[0, 1]] * 3 + [[1, 1]] * 3), np.zeros_like(coords),
    )
    return modal_check(operators, np.array([0.1, 0., 0., 0., 0., 0.]), 0, MODULUS)


def run_mechanisms(index, role_by_case, history_ids):
    tick = perf_counter()
    case_ids = list(dict.fromkeys([1778, 10680, 3051, 7269, 11417, *history_ids]))
    audits = []
    physical = []
    for cid in case_ids:
        case = index[cid]
        existing = read_record(cid)
        healthy_id = existing["observations"]["healthy_reference"]["case_id"]
        area_record, original_audit = convert_neutral(case, healthy_id, role_by_case[cid])
        audits.append(original_audit)
        # Use real damaged frames of three shapes for the controlled equal-EA comparison.
        if cid not in (3051, 7269, 11417):
            continue
        replay = modulus_replay_tables(case, area_record)
        modulus_record, replay_audit = convert_neutral(case, healthy_id, role_by_case[cid], replay)
        audits.append(replay_audit)
        operators = TrussOperators.from_record(area_record)
        members = [m["id"] for m in area_record["topology"]["members"]]
        area_factors = parameter_factors(members, decode_record(area_record))
        modulus_factors = parameter_factors(members, decode_record(modulus_record))
        ua, fa = operators.responses(*area_factors)
        ue, fe = operators.responses(*modulus_factors)
        intact = np.ones(len(members))
        severity = 1 - modulus_factors[1]
        levels = (0., 0.25, 0.50, 0.75, 1.)
        frequency = np.stack([np.exp(operators.responses(intact, 1 - t * severity)[1]) for t in levels])
        frequency_steps = np.diff(frequency, axis=0)
        tolerance = 1e-10 * frequency[:-1]
        # The largest modal effect among damaged members avoids ill-conditioned ratios.
        highest_mode_slopes = []
        values, basis = modes(operators.k0, operators.m0)
        for i in np.flatnonzero(severity):
            slopes = modal_derivative(values, basis, -operators.element_k[i], np.zeros_like(operators.m0))
            highest_mode_slopes.append((np.linalg.norm(slopes[:8]), int(i)))
        member = max(highest_mode_slopes)[1]
        damage = 0.10 * np.eye(len(members))[member]
        physical.append({
            "case_id": cid, "member_ids": [m.member_id for m in decode_record(area_record)],
            "modal_derivative_member_id": members[member],
            "static_relative_l2": float(np.linalg.norm(ua - ue) / max(np.linalg.norm(ua), 1e-30)),
            "area_frequency_hz": np.exp(fa).tolist(), "modulus_frequency_hz": np.exp(fe).tolist(),
            "modulus_damage_path_scale": levels, "modulus_frequency_path_hz": frequency.tolist(),
            "modulus_positive_frequency_steps": int((frequency_steps > tolerance).sum()),
            "modulus_max_frequency_step_hz": float(frequency_steps.max()),
            "modal_derivatives": [modal_check(operators, damage, member, kind) for kind in (AREA, MODULUS)],
        })
    return {
        "source_audits": audits, "physical_checks": physical, "near_repeat_fixture": near_repeat_fixture(),
        "modal_central_step": MODAL_STEP, "near_repeat_relative_gap_threshold": MODAL_GAP,
        "roundtrip_errors": sum(row["roundtrip_errors"] for row in audits),
        "legacy_mistags": sum(len(row["legacy_mistags"]) for row in audits),
        "timing_seconds": perf_counter() - tick,
    }


def binary_metrics(y, score):
    """Non-interpolated average precision and tie-aware trapezoidal ROC area."""
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite classifier score")
    order = np.argsort(-score, kind="stable")
    sorted_scores = score[order]
    last = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(score) - 1]
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)[last]
    fp = 1 + last - tp
    if not 0 < tp[-1] < len(y):
        raise ValueError("AP/AUROC require both classes")
    recall = tp / tp[-1]
    ap = np.diff(np.r_[0., recall]) @ (tp / (tp + fp))
    auc = np.trapezoid(np.r_[0., recall], np.r_[0., fp / fp[-1]])
    return {"ap": float(ap), "auroc": float(auc), "positives": int(tp[-1]), "edges": len(y)}


def within_case_metrics(case_ids_by_edge, y, score):
    """Average ranking metrics across damaged cases, with healthy cases excluded."""
    breaks = np.flatnonzero(case_ids_by_edge[1:] != case_ids_by_edge[:-1]) + 1
    values = [binary_metrics(labels, scores)
              for labels, scores in zip(np.split(y, breaks), np.split(score, breaks), strict=True)
              if 0 < labels.sum() < len(labels)]
    return {"n_cases": len(values), **{
        metric: float(np.mean([row[metric] for row in values])) for metric in ("ap", "auroc")
    }}


def leakage_features(static, sensor_mask):
    pos, support, pairs = (static[k] for k in ("pos", "bc", "pairs"))
    i, j = pairs.T
    degree = np.bincount(pairs.ravel(), minlength=len(pos))
    width = max(len(pairs) - 1, 1)
    order = np.arange(len(pairs)) / width
    geom = np.column_stack((
        static["geometry"][:, 0], np.abs(static["geometry"][:, 1:]),
        (pos[i] + pos[j]) / 2, np.abs(pos[i] - pos[j]),
        np.minimum(degree[i], degree[j]), np.maximum(degree[i], degree[j]),
        support[i] + support[j], np.abs(support[i] - support[j]),
        sensor_mask[i] & sensor_mask[j], sensor_mask[i] | sensor_mask[j],
        np.broadcast_to(static["descriptor"], (len(pairs), 4)),
    ))
    return geom, order


def gather_leakage_cases(case_ids, index, rng):
    all_features, all_order, labels, permuted, per_edge_cases, per_edge_st = [], [], [], [], [], []
    geometry_cache = {}
    for cid in case_ids:
        case = index[cid]
        record = read_record(cid)
        if case.group_key not in geometry_cache:
            static = graph_parts(record)
            mask = np.ones(static["n_nodes"], dtype=bool)
            geometry_cache[case.group_key] = (
                *leakage_features(static, mask),
                {i: j for j, i in enumerate(static["member_id"])},
            )
        features, order, members = geometry_cache[case.group_key]
        member_ids = [m["id"] for m in record["topology"]["members"]]
        if member_ids != list(members):
            raise ValueError(f"Member order varies within geometry for case {cid}")
        y = np.zeros(len(features), dtype=np.int8)
        for row in record["state"]["members"]:
            y[members[row["member_id"]]] = 1
        if int(y.sum()) != case.n_damage:
            raise ValueError(f"Damage count does not match raw case_info for case {cid}")
        y_null = np.zeros_like(y)
        y_null[rng.choice(len(y), size=case.n_damage, replace=False)] = 1
        all_features.append(features)
        all_order.append(order)
        labels.append(y)
        permuted.append(y_null)
        per_edge_cases.append(np.full(len(y), cid))
        per_edge_st.append(np.full(len(y), case.structure_type))
    return tuple(np.concatenate(parts) for parts in (
        all_features, all_order, labels, permuted, per_edge_cases, per_edge_st,
    ))


def train_logistic(x, y, test):
    """L2 logistic regression solved by Newton steps with backtracking."""
    started = perf_counter()
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.
    x = np.column_stack((np.ones(len(x)), (x - center) / scale))
    test = np.column_stack((np.ones(len(test)), (test - center) / scale))
    weights = np.zeros(x.shape[1])
    p = y.mean()
    weights[0] = np.log(p / (1 - p))
    penalty = np.full(len(weights), 1e-4)
    penalty[0] = 0.

    def loss(w):
        logits = x @ w
        return np.mean(np.logaddexp(0., logits) - y * logits) + (penalty * w) @ w / 2

    for iterations in range(1, 31):
        logits = x @ weights
        p = np.exp(-np.logaddexp(0., -logits))
        gradient = x.T @ (p - y) / len(y) + penalty * weights
        if np.linalg.norm(gradient, ord=np.inf) < 1e-8:
            break
        hessian = (x.T * (p * (1 - p))) @ x / len(y) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        current = loss(weights)
        while loss(weights - step) >= current:
            step *= 0.5
            if np.linalg.norm(step) < 1e-12:
                raise RuntimeError("Logistic solver failed to find a descent step")
        weights -= step
    if np.linalg.norm(gradient, ord=np.inf) >= 1e-8:
        raise RuntimeError("Logistic solver failed convergence")
    return test @ weights, {
        "l2": 1e-4, "iterations": iterations, "gradient_linf": float(np.max(np.abs(gradient))),
        "seconds": perf_counter() - started,
    }


def mask_response(batch):
    masked = batch.clone()
    # Paired checkpoint channel layout from UsrpV2Dataset._build. The geometry,
    # loads, supports and all sensor-presence flags are kept.
    masked.x[:, 6:12] = 0
    masked.edge_attr[:, 3:5] = 0
    masked.member_attr[:, 3:5] = 0
    masked.global_features[:, 4:] = 0
    return masked


@torch.no_grad()
def frozen_response_test(case_ids, expected_labels):
    tick = perf_counter()
    model, checkpoint = load_checkpoint(INVERSE_CHECKPOINT, torch.device("cpu"))
    features = FeatureConfig.from_dict(checkpoint["config"]["features"])
    if checkpoint["dimensions"] != {"node_dim": 13, "edge_dim": 6, "global_dim": 20, "n_modes": 8}:
        raise ValueError("Unexpected channel layout at the frozen response mask")
    features.cache_in_memory = False
    model.eval().requires_grad_(False)
    dataset = UsrpV2Dataset(USRP, case_ids, features)
    y, observed, masked = [], [], []
    for start in range(0, len(case_ids), 16):
        batch = Batch.from_data_list([dataset[i] for i in range(start, min(start + 16, len(case_ids)))])
        y.append(batch.y_damage.numpy() > 0)
        # Log odds of any damage vs healthy, equivalent ranking to 1-p(healthy)
        # in exact arithmetic and stable for probabilities rounded to zero.
        for data, target in ((batch, observed), (mask_response(batch), masked)):
            logits = model(data)["state_logits"]
            target.append((logits[:, 1:].logsumexp(dim=-1) - logits[:, 0]).numpy())
    np.testing.assert_array_equal(np.concatenate(y), expected_labels)
    return {
        "observed": binary_metrics(expected_labels, np.concatenate(observed)),
        "response_zeroed": binary_metrics(expected_labels, np.concatenate(masked)),
        "seconds": perf_counter() - tick, "checkpoint_split_path": checkpoint["split_path"],
    }


def generator_edge_order(index, test_ids, cases_by_edge, y, y_null):
    """Verify the documented APDL cyclic edge-selection rule on single-damage test cases."""
    group_bins = {}
    for case in index.values():
        if case.damage_variant != 1:
            continue
        st = case.structure_type
        size_bin = (case.n_levels - 4 if st == 3
                    else case.n_panels // 4 - 1 if st == 5
                    else case.n_panels // 2 - 2)
        group_bins[case.group_key] = size_bin
    counters = Counter()
    ranks = {}
    for key, size_bin in sorted(group_bins.items()):
        bin_key = (key[0], size_bin)
        counters[bin_key] += 1
        ranks[key] = counters[bin_key]
    n_single = n_match = 0
    score = np.zeros(len(y))
    test_single = np.zeros(len(y), dtype=bool)
    for cid in test_ids:
        case = index[cid]
        if case.n_damage != 1:
            continue
        n_single += 1
        seq = 3 * (ranks[case.group_key] - 1) + case.damage_variant - 2
        offset = (20260904 + 1009 * case.structure_type + 97 * group_bins[case.group_key]) % case.n_elements
        predicted_id = (offset + (case.n_elements - 1) * seq) % case.n_elements + 1
        record = read_record(cid)
        members = np.asarray([m["id"] for m in record["topology"]["members"]])
        rows = np.flatnonzero(cases_by_edge == cid)
        selected = rows[members == predicted_id]
        if len(selected) != 1:
            raise ValueError(f"APDL member ID {predicted_id} missing in case {cid}")
        score[selected] = 1
        test_single[rows] = True
        n_match += int(y[selected][0])
    return {
        "single_damage_cases": n_single, "exact_member_matches": n_match,
        "uses_generator_metadata_offline_only": True, "generator_seed": 20260904,
        "rule_real_labels": binary_metrics(y[test_single], score[test_single]),
        "rule_shuffled_labels": binary_metrics(y_null[test_single], score[test_single]),
    }


def run_leakage(index, interpolation, probe30):
    start = perf_counter()
    train_ids, test_ids = list(probe30["train"]), list(interpolation["test"])
    groups = lambda ids: {index[cid].group_key for cid in ids}
    train_groups, test_groups = groups(train_ids), groups(test_ids)
    overlapping = train_groups & test_groups
    frozen_overlap = test_groups & groups(interpolation["train"] + interpolation["val"])
    if overlapping or frozen_overlap or test_groups & groups(probe30["val"]):
        raise ValueError("Mother geometry appears across train/tuning and test")
    # Fingerprint coordinates, topology and support independently of labels and IDs.
    from hashlib import sha256
    import json
    representative = {case.group_key: case.case_id for case in index.values() if case.damage_variant == 1}

    def signatures(group_keys):
        result = set()
        for key in sorted(group_keys):
            record = read_record(representative[key])
            body = [record["topology"]["nodes"], record["topology"]["members"],
                    record["physics"]["boundary_conditions"]["entries"]]
            result.add(sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
        return result

    train_signatures, test_signatures = signatures(train_groups), signatures(test_groups)
    fingerprints_overlap = train_signatures & test_signatures
    if fingerprints_overlap:
        raise ValueError("Repeated geometry/support fingerprint across train and test")
    rng = np.random.default_rng(LEAKAGE_SEED)
    x, order_x, y, y_null, _, _ = gather_leakage_cases(train_ids, index, rng)
    tx, order_tx, ty, ty_null, cases_by_edge, topology_by_edge = gather_leakage_cases(test_ids, index, rng)
    feature_seconds = perf_counter() - start
    score, fit = train_logistic(x, y, tx)
    null_score, null_fit = train_logistic(x, y_null, tx)
    actual = binary_metrics(ty, score)
    null = binary_metrics(ty_null, null_score)
    prevalence = float(ty.mean())
    delta_ap = actual["ap"] - prevalence
    delta_null = actual["ap"] - null["ap"]
    red = delta_ap > 0.05 or delta_null > 0.05 or actual["auroc"] > 0.60
    generator = generator_edge_order(index, test_ids, cases_by_edge, ty, ty_null)
    by_topology = {
        str(st): binary_metrics(ty[topology_by_edge == st], score[topology_by_edge == st])
        for st in np.unique(topology_by_edge)
    }
    _, case_positions, graph_sizes = np.unique(cases_by_edge, return_inverse=True, return_counts=True)
    if len(graph_sizes) != len(test_ids):
        raise ValueError("Invalid case sizes in edge-level evaluation")
    size_control = 1 / graph_sizes[case_positions]
    conditional = {
        "within_case_geometry": within_case_metrics(cases_by_edge, ty, score),
        "within_case_stratified_shuffle": within_case_metrics(cases_by_edge, ty_null, null_score),
        "inverse_graph_size_only_pooled_true": binary_metrics(ty, size_control),
        "inverse_graph_size_only_pooled_shuffled": binary_metrics(ty_null, size_control),
    }
    source = {}
    if red:
        for offset, name in ((0, "geometry"), (9, "support_and_mask")):
            cols = np.arange(9) if offset == 0 else np.arange(9, 15)
            sub_score, sub_fit = train_logistic(x[:, cols], y, tx[:, cols])
            source[name] = {**binary_metrics(ty, sub_score), "fit": sub_fit}
        edge_score, edge_fit = train_logistic(order_x[:, None], y, order_tx[:, None])
        source["within_graph_edge_order_only"] = {**binary_metrics(ty, edge_score), "fit": edge_fit}
    frozen = frozen_response_test(test_ids, ty)
    return {
        "train_case_ids": train_ids, "test_case_ids": test_ids, "train_mother_geometries": len(train_groups),
        "test_mother_geometries": len(test_groups), "case_id_overlap": len(set(train_ids) & set(test_ids)),
        "mother_geometry_overlap": len(overlapping), "geometry_fingerprint_overlap": len(fingerprints_overlap),
        "features": [
            "length and unsigned orientation", "midpoint and endpoint separation",
            "end-node degrees", "support masks", "sensor masks (full at every node)", "graph size and extents",
        ],
        "true": actual, "random_prevalence": {"ap": prevalence, "auroc": 0.5},
        "shuffle_train_and_test": null, "shuffle_train_fixed_true_test": binary_metrics(ty, null_score),
        "true_train_shuffle_test": binary_metrics(ty_null, score),
        "stratification": "Within each case in its mother geometry, uniformly sample edges without replacement; preserve exact case damage count.",
        "delta_ap_vs_prevalence": delta_ap, "delta_ap_vs_shuffle": delta_null,
        "primary_screen_red": red, "actual_by_topology": by_topology,
        "graph_size_controls": conditional,
        "triggered_feature_checks": source, "generator_single_edge_order_audit": generator,
        "frozen_inverse": frozen,
        "timing": {"feature_seconds": feature_seconds, "true_fit": fit, "shuffle_fit": null_fit,
                   "total_seconds": perf_counter() - start},
    }


def raw_index_and_label_census():
    index = index_by_id(read_case_info(path) for path in iter_case_dirs(RAW))
    counts = Counter()
    case_counts = Counter()
    for case in index.values():
        losses = read_losses(read_whitespace_table(case.case_dir / "damage_label.txt"))
        if len(losses) != case.n_damage:
            raise ValueError(f"Raw label count mismatch in case {case.case_id}")
        mechanisms = [loss.mechanism for loss in losses]
        counts.update(mechanisms)
        case_counts.update(set(mechanisms))
    return index, {
        "raw_case_count": len(index),
        "member_label_counts": {kind: counts[kind] for kind in (AREA, MODULUS)},
        "case_counts_with_mechanism": {kind: case_counts[kind] for kind in (AREA, MODULUS)},
    }


def asset_digests():
    paths = (
        ROOT / "AGENT_PROTOCAL.txt", ROOT / "最终目标.txt", ROOT / "Phase_1/04_approved_spec.md",
        ROOT / "Phase_1/temp_advice_04.txt", STAGE / "stage3_usrp/convert.py",
        STAGE / "stage3_usrp/usrp.py", STAGE / "stage6_usrp_inverse/forward_builder.py",
        STAGE / "stage4_forward/sensitivity.py", STAGE / "stage2_physics/truss_fe.py",
        FRAMEWORK / "src/truss_inverse2/forward.py",
        STAGE / "stage5_usrp_inverse/usrp_inverse_dataset.py", FORWARD_CHECKPOINT,
        INVERSE_CHECKPOINT, INTERPOLATION, PROBE30, HISTORY_GROUPS, PIPELINE_CASES, GENERATOR,
    )
    return {path.relative_to(ROOT).as_posix(): digest(path) if path.is_file() else None for path in paths}


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(LEAKAGE_SEED)
    before = asset_digests()
    index, raw_census = raw_index_and_label_census()
    interpolation, probe30 = load_json(INTERPOLATION), load_json(PROBE30)
    roles = {cid: role for role in ("train", "val", "test") for cid in interpolation[role]}
    index_seconds = perf_counter() - start
    print(f"Read-only raw inventory: {raw_census}", flush=True)
    sensitivity = run_sensitivity(index, interpolation)
    print("Historical sensitivity and directional derivative runs completed.", flush=True)
    mechanisms = run_mechanisms(index, roles, list(map(int, sensitivity["case_results"])))
    print(f"Dual-mechanism round trips completed: {mechanisms['roundtrip_errors']} errors.", flush=True)
    leakage = run_leakage(index, interpolation, probe30)
    print(f"Leakage checks completed: {leakage['true']}, red={leakage['primary_screen_red']}.", flush=True)
    after = asset_digests()
    if before != after:
        raise RuntimeError("Read-only asset digests changed during the probe")
    run = {
        "task_id": "P1-A1", "environment": {
            "python_executable": sys.executable, "python": platform.python_version(),
            "platform": platform.platform(), "numpy": np.__version__, "torch": torch.__version__,
            "torch_geometric": __import__("torch_geometric").__version__, "device": "cpu",
            "python_dont_write_bytecode": sys.dont_write_bytecode,
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "PYTHONUTF8": os.environ.get("PYTHONUTF8"),
        },
        "seeds": {"historical_24": HISTORY_SEED, "leakage_shuffle_and_torch": LEAKAGE_SEED},
        "source_asset_sha256_before_and_after": after,
        "raw_label_census": raw_census, "sensitivity": sensitivity,
        "dual_mechanism": mechanisms, "leakage": leakage,
        "timing": {"raw_index_and_label_census_seconds": index_seconds, "total_seconds": perf_counter() - start},
    }
    output = PROBE / "metrics.json"
    pending = output.with_suffix(".json.tmp")
    pending.write_text(json.dumps(run, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(output)
    print(f"Saved {output.name}", flush=True)


if __name__ == "__main__":
    main()
