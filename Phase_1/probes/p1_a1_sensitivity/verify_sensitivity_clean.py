"""Historical P1-A1 regression of frozen forward-surrogate sensitivities."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from dual_mechanism_codec import FRAMEWORK, STAGE, USRP, TrussOperators, load_json
from forward_builder import build_forward_data, record_response, static_parts
from truss_inverse2.training import load_checkpoint

HISTORY_SEED = 20261101
DELTAS = (1e-4, 1e-2, 0.05)
SMOOTH_TAU = 0.01
FD_STEP = 1e-5
FORWARD_CHECKPOINT = FRAMEWORK / "runs/forward_gnn_fw20/best.pt"
HISTORY_GROUPS = STAGE / "stage2_physics/splits/stage2_val_groups.json"
PIPELINE_CASES = STAGE / "阶段6_代理优化反演/metrics/6.1_pipeline_cases.json"
CHANNELS = ("displacement_head", "frequency_head_step", "frequency_head_smooth")


def read_record(case_id):
    return load_json(USRP / f"case_{case_id:06d}.json")


def graph(static, d, smooth_count=False):
    """Construct checkpoint input from one physical member-damage vector."""
    as_float = lambda x: torch.as_tensor(x, dtype=d.dtype, device=d.device)
    pairs = torch.as_tensor(static["pairs"], device=d.device)
    endpoints = pairs.T.reshape(-1)
    incident = d.repeat(2)
    zeros = d.new_zeros(static["n_nodes"])
    degree = torch.bincount(endpoints, minlength=zeros.numel()).clamp_min(1)
    mean = zeros.index_add(0, endpoints, incident) / degree
    maximum = zeros.scatter_reduce(0, endpoints, incident, reduce="amax", include_self=False)
    count = (-torch.expm1(-d / SMOOTH_TAU)).sum() if smooth_count else (d > 0).sum().to(d)
    weights = d / count.clamp_min(1.0)
    moments = as_float(static["member_feats"]).T @ weights
    global_features = torch.cat((as_float(static["descriptor"]),
                                 torch.stack((d.mean(), d.max(), count)), moments))
    geometry = as_float(static["geometry"])
    member_attr = torch.cat((geometry, d[:, None]), dim=1)
    reverse = member_attr * d.new_tensor([1, -1, -1, 1])
    pos = as_float(static["pos"])
    x = torch.cat((pos, as_float(static["bc"]), as_float(static["loads_scaled"]),
                   mean[:, None], maximum[:, None]), dim=1)
    return Data(
        x=x, pos=pos, edge_attr=torch.cat((member_attr, reverse)), member_attr=member_attr,
        edge_index=torch.as_tensor(static["edge_index"], device=d.device),
        member_index=pairs.T, member_id=torch.as_tensor(static["member_id"], device=d.device),
        global_features=global_features[None, :],
        sensor_mask=torch.ones(static["n_nodes"], dtype=torch.bool, device=d.device),
        free_dof=as_float(static["free_dof"]),
        displacement_scale=d.new_tensor([static["displacement_scale"]]),
    )


def graph_parts(record):
    static = static_parts(record)
    static["member_id"] = np.array([m["id"] for m in record["topology"]["members"]])
    return static


def feature_audit(record, static, damage):
    expected = build_forward_data(record, damage)
    actual = graph(static, torch.as_tensor(damage, dtype=torch.float32))
    fields = {}
    for key in expected.keys():
        if key == "batch":
            continue
        left, right = actual[key], expected[key]
        if left.shape != right.shape:
            raise ValueError(f"Feature shape mismatch: {key}")
        delta = (left.to(torch.float64) - right.to(torch.float64)).abs()
        fields[key] = {
            "max_abs": float(delta.max()), "reference_zeros": int((right == 0).sum()),
        }
    return fields


def log_frequency_delta(after_hz, before_hz):
    return np.log(after_hz) - np.log(before_hz)


def displacement_target(healthy, current):
    delta = current - healthy
    absolute = float(np.linalg.norm(delta))
    relative = absolute / max(float(np.linalg.norm(healthy)), 1e-30)
    return delta, {
        "absolute_l2_m": absolute, "relative_l2": relative,
        "absolute_max_m": float(np.max(np.abs(delta))),
        "eligible": absolute > 1e-12 and relative > 1e-8,
    }


@torch.no_grad()
def predict_families(model, static, damages, smooth_count, batch_size=16):
    dtype = next(model.parameters()).dtype
    outputs = []
    free = static["free_dof"].astype(bool)
    for start in range(0, len(damages), batch_size):
        rows = damages[start:start + batch_size]
        batch = Batch.from_data_list([graph(static, torch.as_tensor(d, dtype=dtype), smooth_count)
                                      for d in rows])
        pred = model(batch)
        u = pred["displacement"].numpy().reshape(len(rows), *free.shape)[:, free]
        outputs.append((u, pred["log_frequency"].numpy()))
    return tuple(np.concatenate(parts) for parts in zip(*outputs, strict=True))


def describe(values):
    values = np.asarray([value for value in values if value is not None])
    if not len(values):
        return {"n": 0, "median": None, "p10": None, "negative_fraction": None}
    return {
        "n": len(values), "median": float(np.median(values)), "p10": float(np.quantile(values, 0.1)),
        "negative_fraction": float((values < 0).mean()),
    }


def compare(fe, neural, target, fe_floor, target_eligible):
    fe_norm = np.linalg.norm(fe, axis=1)
    nn_norm = np.linalg.norm(neural, axis=1)
    usable_fe = fe_norm > fe_floor
    usable_nn = nn_norm > 1e-15
    both = usable_fe & usable_nn
    cos = np.full(len(fe), np.nan)
    ratio = cos.copy()
    cos[both] = np.clip(np.sum(fe[both] * neural[both], axis=1) / (fe_norm[both] * nn_norm[both]), -1, 1)
    ratio[usable_fe] = nn_norm[usable_fe] / fe_norm[usable_fe]
    ranks = {}
    if target_eligible and min(usable_fe.sum(), usable_nn.sum()) >= 5:
        target_unit = target / np.linalg.norm(target)
        for name, signatures, norm, valid in [
            ("fe", fe, fe_norm, usable_fe), ("nn", neural, nn_norm, usable_nn),
        ]:
            ids = np.flatnonzero(valid)
            similarity = (signatures[ids] @ target_unit) / norm[ids]
            order = np.argsort(-similarity, kind="stable")
            ranks[name] = ids[order[:5]].tolist()
            ranks[f"{name}_rank_5_to_6_cosine_margin"] = (
                float(similarity[order[4]] - similarity[order[5]]) if len(order) > 5 else None
            )
        ranks["agreement"] = len(set(ranks["fe"]) & set(ranks["nn"])) / 5
    keep = lambda values: [float(x) if np.isfinite(x) else None for x in values]
    return {"cos": keep(cos), "amplitude_ratio_nn_over_fe": keep(ratio),
            "fe_below_floor": int((~usable_fe).sum()), "nn_below_floor": int((~usable_nn).sum()),
            "top5": ranks or None}


def history_case(model, case_id, legacy_precision_model=None):
    rec = read_record(case_id)
    h_id = rec["observations"]["healthy_reference"]["case_id"]
    healthy = read_record(h_id)
    static = graph_parts(healthy)
    n_members = static["n_members"]
    zero = np.zeros(n_members)
    operators = TrussOperators.from_record(healthy)
    u0, logf0 = operators.responses(1 - zero, 1 - zero)
    u_h, u_current = record_response(healthy), record_response(rec)
    free = static["free_dof"].astype(bool)
    target_u, eligibility = displacement_target(u_h["u"][free], u_current["u"][free])
    target_f = log_frequency_delta(u_current["freq"], u_h["freq"])
    frequency_eligible = bool(np.linalg.norm(target_f) > 1e-12)
    damaged = rec["state"]["members"]
    audit_vector = zero.copy()
    member_rows = {member_id: i for i, member_id in enumerate(static["member_id"])}
    for member in damaged:
        audit_vector[member_rows[member["member_id"]]] = member["ratio"]
    # One healthy graph per run, then all members at each predeclared step.
    grid = np.concatenate(([zero], *(step * np.eye(n_members) for step in DELTAS)))
    timings = {}
    start = perf_counter()
    fe = [operators.responses(1 - step * np.eye(n_members), 1 - zero) for step in DELTAS]
    timings["fe_seconds"] = perf_counter() - start
    start = perf_counter()
    step_u, step_f = predict_families(model, static, grid, False)
    smooth_u, smooth_f = predict_families(model, static, grid, True)
    timings["nn_seconds"] = perf_counter() - start
    displacement_count_effect = float(np.max(np.abs(step_u - smooth_u)))
    rows = {}
    scale = static["displacement_scale"]
    floor = max(1e-12, 1e-8 * float(np.linalg.norm(u0)))
    precision_audit = {}
    for i, delta in enumerate(DELTAS):
        index = slice(1 + i * n_members, 1 + (i + 1) * n_members)
        fe_u, fe_f = fe[i]
        rows[str(delta)] = {
            "displacement_head": compare((fe_u - u0) / scale, step_u[index] - step_u[0],
                                         target_u / scale, floor / scale, eligibility["eligible"]),
            "frequency_head_step": compare(fe_f - logf0, step_f[index] - step_f[0],
                                           target_f, 1e-12, frequency_eligible),
            "frequency_head_smooth": compare(fe_f - logf0, smooth_f[index] - smooth_f[0],
                                             target_f, 1e-12, frequency_eligible),
            "frequency_nn_minus_smoothed_l2_by_member": np.linalg.norm(
                (step_f[index] - step_f[0]) - (smooth_f[index] - smooth_f[0]), axis=1,
            ).tolist(),
        }
        for channel in CHANNELS:
            rank = rows[str(delta)][channel]["top5"]
            if rank:
                rank["fe_member_ids"] = static["member_id"][rank.pop("fe")].tolist()
                rank["nn_member_ids"] = static["member_id"][rank.pop("nn")].tolist()
        if i == 0 and legacy_precision_model is not None:
            for smooth, channel in ((False, "frequency_head_step"), (True, "frequency_head_smooth")):
                # Use the full grid to preserve the original batch boundaries.
                _, legacy_logf = predict_families(legacy_precision_model, static, grid, smooth)
                legacy_rank = compare(fe_f - logf0, legacy_logf[index] - legacy_logf[0],
                                      target_f, 1e-12, frequency_eligible)["top5"]
                primary_rank = rows[str(delta)][channel]["top5"]
                if legacy_rank and primary_rank:
                    old_ids = static["member_id"][legacy_rank["nn"]].tolist()
                    new_ids = primary_rank["nn_member_ids"]
                    precision_audit[channel] = {
                        "float32_nn_member_ids": old_ids,
                        "float64_nn_member_ids": new_ids,
                        "top5_membership_changed": set(old_ids) != set(new_ids),
                        "float32_rank_5_to_6_cosine_margin": legacy_rank["nn_rank_5_to_6_cosine_margin"],
                        "float64_rank_5_to_6_cosine_margin": primary_rank["nn_rank_5_to_6_cosine_margin"],
                    }
    return {
        "case_id": case_id, "healthy_case_id": h_id, "member_ids_in_column_order": static["member_id"].tolist(),
        "actual_damage_member_ids": [m["member_id"] for m in damaged],
        "displacement_target": eligibility, "frequency_target_l2_log_hz": float(np.linalg.norm(target_f)),
        "frequency_target_eligible": frequency_eligible, "target_log_frequency_delta": target_f.tolist(),
        "feature_audit": feature_audit(healthy, static, audit_vector),
        "max_displacement_change_from_switching_count": displacement_count_effect,
        "steps": rows, "smallest_step_frequency_precision_audit": precision_audit, "timing": timings,
    }


def jacobian_check(model, topological_record, member, smooth, point, side):
    """Directional autograd and finite difference along one positive damage coordinate."""
    static = graph_parts(topological_record)
    direction = torch.eye(static["n_members"], dtype=torch.float64)[member]
    free = torch.as_tensor(static["free_dof"], dtype=torch.bool)

    def response(x):
        batch = Batch.from_data_list([graph(static, x * direction, smooth)])
        result = model(batch)
        return torch.cat((result["displacement"][free], result["log_frequency"][0]))

    x = torch.tensor(point, dtype=torch.float64, requires_grad=True)
    _, derivative = torch.autograd.functional.jvp(response, x, torch.ones_like(x))
    with torch.no_grad():
        if side == "right":
            estimates = {str(step): (response(x + step) - response(x)) / step for step in DELTAS}
        else:
            estimates = {str(FD_STEP): (response(x + FD_STEP) - response(x - FD_STEP)) / (2 * FD_STEP)}
    n_free = int(free.sum())
    return {
        str(step): {
            name: {
                "autograd_l2": float(d.norm()), "fd_l2": float(fd.norm()),
                "absolute_l2": float((fd - d).norm()),
                "relative_l2": float((fd - d).norm()) / max(float(fd.norm()), 1e-15),
                "autograd": d.tolist(), "fd": fd.tolist(),
            } for name, d, fd in (
                ("displacement_head", derivative[:n_free], estimate[:n_free]),
                ("frequency_head", derivative[n_free:], estimate[n_free:]),
            )
        } for step, estimate in estimates.items()
    }


def interior_probe(model):
    case = read_record(10680)
    healthy = read_record(case["observations"]["healthy_reference"]["case_id"])
    static = graph_parts(healthy)
    operators = TrussOperators.from_record(healthy)
    u, _ = operators.responses(1 - 0.05 * np.eye(operators.n_members), np.ones(operators.n_members))
    uh, _ = operators.responses(np.ones(operators.n_members), np.ones(operators.n_members))
    sensitivity = np.linalg.norm(u - uh, axis=1)
    ids = static["member_id"]
    zero = int(np.flatnonzero(ids == 37)[0])
    assert sensitivity[zero] < 1e-12
    first = int(np.argmax(sensitivity))
    directions = np.abs(static["geometry"][:, 1:])
    different = np.linalg.norm(directions - directions[first], axis=1) > 0.1
    second = int(np.argmax(np.where(different, sensitivity, -np.inf)))
    assert sensitivity[second] > 1e-12
    model.double()
    return {
        "healthy_case_id": healthy["case_id"], "reference_damaged_case_id": case["case_id"],
        "records": [{
            "member_id": int(ids[member]), "selection": reason,
            "fe_0_05_displacement_delta_l2_m": float(sensitivity[member]),
            "count_variants": {
                label: {
                    "interior_0_10_central": jacobian_check(model, healthy, member, smooth, 0.10, "central"),
                    "healthy_one_sided_vs_autograd_at_zero": jacobian_check(model, healthy, member, smooth, 0, "right"),
                } for label, smooth in (("step", False), ("smooth", True))
            },
        } for member, reason in ((first, "largest FE static response"),
                                 (second, "largest FE static response with different orientation"),
                                 (zero, "original load zero-sensitivity member"))],
    }


def aggregate(cases):
    result = {}
    for step in map(str, DELTAS):
        result[step] = {}
        for channel in CHANNELS:
            rows = [case["steps"][step][channel] for case in cases]
            results = {"cos": describe([x for row in rows for x in row["cos"]]),
                       "amplitude_ratio": describe([x for row in rows for x in row["amplitude_ratio_nn_over_fe"]])}
            overlaps = [row["top5"]["agreement"] for row in rows if row["top5"] is not None]
            results["top5_mean"] = float(np.mean(overlaps)) if overlaps else None
            results["top5_n_cases"] = len(overlaps)
            results["top5_exact_set_matches"] = overlaps.count(1.0)
            results["excluded_fe_deltas"] = sum(row["fe_below_floor"] for row in rows)
            results["members_evaluated"] = sum(len(row["cos"]) for row in rows)
            result[step][channel] = results
    return result


def run_sensitivity(index, interpolation):
    tick = perf_counter()
    old = [row["case_id"] for row in load_json(PIPELINE_CASES)["cases"]]
    groups = defaultdict(list)
    for case in index.values():
        if case.n_damage:
            groups[case.group_key].append(case.case_id)
    rng = np.random.default_rng(HISTORY_SEED)
    group_keys = list(map(tuple, load_json(HISTORY_GROUPS)[:24]))
    historical = [int(rng.choice(sorted(groups[key]))) for key in group_keys]
    role_by_case = {case_id: role for role in ("train", "val", "test") for case_id in interpolation[role]}
    legacy_model, _ = load_checkpoint(FORWARD_CHECKPOINT, torch.device("cpu"))
    legacy_model.eval().requires_grad_(False)
    model = deepcopy(legacy_model).double()
    results = {case_id: history_case(model, case_id, legacy_model if case_id in historical else None)
               for case_id in dict.fromkeys(old + historical)}
    sweep_seconds = perf_counter() - tick
    tick_interior = perf_counter()
    interior = interior_probe(model)
    precision_rows = {}
    for channel in ("frequency_head_step", "frequency_head_smooth"):
        compared = [cid for cid in historical if channel in results[cid]["smallest_step_frequency_precision_audit"]]
        changed = [cid for cid in compared
                   if results[cid]["smallest_step_frequency_precision_audit"][channel]["top5_membership_changed"]]
        precision_rows[channel] = {
            "compared_case_ids": compared, "changed_membership_case_ids": changed,
            "n_compared": len(compared), "n_changed_membership": len(changed),
        }
    return {
        "legacy_six": {"case_ids": old, "aggregate": aggregate([results[i] for i in old])},
        "historical_24": {
            "group_keys": group_keys, "case_ids": historical,
            "source_split_roles": {role: sum(role_by_case[i] == role for i in historical)
                                   for role in ("train", "val", "test")},
            "aggregate": aggregate([results[i] for i in historical]),
            "smallest_step_frequency_precision_audit": {"delta": DELTAS[0], **precision_rows},
        },
        "case_results": results, "interior_and_healthy_autograd": interior,
        "settings": {"damage_steps": DELTAS, "finite_difference_step": FD_STEP,
                     "smooth_count_tau": SMOOTH_TAU, "checkpoint_sweep_dtype": "float64",
                     "precision_comparison_dtype": "float32",
                     "checkpoint_static_features": "legacy feature builder outputs, cast to sweep dtype",
                     "interior_model_dtype": "float64", "fe_candidate_mechanism": "axial_area_loss"},
        "timing": {"sweeps_seconds": sweep_seconds, "derivative_checks_seconds": perf_counter() - tick_interior,
                   "total_seconds": perf_counter() - tick},
    }
