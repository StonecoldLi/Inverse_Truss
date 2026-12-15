"""Shared observed inputs and fixed candidate budgets for the 2D comparisons."""
from math import ceil

import numpy as np
from axial_fe import MODES, planar
from scipy.optimize import least_squares, lsq_linear, minimize
import torch
from torch_geometric.data import Batch, Data

from freeze_clean_splits_2d import FRAMEWORK, FROZEN, SEED, read, record
from forward_builder import differentiable_forward_data, static_parts
from screen_observability import (archive_logf, archive_u, classify, damage_vector, make_whitening,
                                  planar_regions, rank_summary, response_2d)
from truss_inverse2.calibration import apply_temperature
from truss_inverse2.training import load_checkpoint

CHECKPOINTS = {
    "forward_gnn_fw20": "forward_gnn_fw20",
    "usrp_gnn": "usrp_repro/usrp_gnn",
    "usrp_gnn_disponly": "usrp_repro_5p3/usrp_gnn_disponly",
    "paired_joint_probe30": "planar_inverse_optimization/paired_joint_probe30",
}
BUDGETS = (3, 5)
MAX_DAMAGE = .5
MAX_NN_ITER = 18
MAX_FE_EVALS = 30


def upper_order_statistic(values, alpha=.05):
    values = np.sort(values)
    index = ceil((len(values) + 1) * (1 - alpha))
    if index > len(values):
        raise ValueError("Insufficient independent calibration events")
    return float(values[index - 1])


def alarm_statistic(observation, jacobian):
    norm = np.linalg.norm(jacobian, axis=0)
    standardized = np.divide(observation @ jacobian, norm, out=np.zeros_like(norm),
                             where=norm > 1e-10)
    return float(max(0., standardized.max()))


def observe_displacement(current, healthy, fe, sigma, case_id):
    """The observation boundary for all displacement-only arms."""
    u, h = archive_u(current), archive_u(healthy)
    noise = np.random.default_rng([SEED, 2, case_id]).normal(size=len(fe.free)) * sigma
    u.ravel()[fe.free] += noise
    return u, h


def observe_frequency(current, healthy, sigma, case_id):
    noise = np.random.default_rng([SEED, 3, case_id]).normal(size=MODES) * sigma
    return archive_logf(current) + noise, archive_logf(healthy)


def read_channel(current, ref, fe, case_id, displacement_sigma, frequency_sigma=None):
    u, h = observe_displacement(current, ref, fe, displacement_sigma, case_id)
    raw = (u - h).ravel()[fe.free]
    if frequency_sigma is None:
        return u, h, raw, None
    curr_f, ref_f = observe_frequency(current, ref, frequency_sigma, case_id)
    return u, h, np.r_[raw, curr_f - ref_f], (curr_f, ref_f)


def displacement_graph(static, u, h):
    """Match the clean frozen USRP paired features without reading labels or frequencies."""
    u, h = u / static["displacement_scale"], h / static["displacement_scale"]
    pos, bc, loads = (static[k] for k in ("pos", "bc", "loads_scaled"))
    geom, pairs = static["geometry"], static["pairs"]
    mask = np.ones(len(u))
    diff = u - h
    strain = lambda x: np.einsum("ij,ij->i", x[pairs[:, 1]] - x[pairs[:, 0]], geom[:, 1:]) / geom[:, 0]
    member = np.column_stack((geom, strain(h), strain(diff), np.ones(len(pairs))))
    x = np.column_stack((pos, bc, loads, h, diff, u, mask))
    f32 = lambda a: torch.as_tensor(a, dtype=torch.float32)
    return Data(x=f32(x), edge_attr=f32(np.vstack((member, member * [1, -1, -1, 1, 1, 1]))),
                member_index=torch.as_tensor(pairs.T.copy()), member_attr=f32(member),
                edge_index=torch.as_tensor(static["edge_index"]),
                global_features=f32(static["descriptor"][None, :]),
                batch=torch.zeros(len(u), dtype=torch.long))


def add_frequency(data, current_logf, healthy_logf, healthy_record):
    members = healthy_record["topology"]["members"]
    coords = [(n["x"], n["z"]) for n in healthy_record["topology"]["nodes"]]
    length = np.ptp(coords, axis=0).max()
    factor = length * np.sqrt(members[0]["density"] / np.median([m["nominal_modulus"] for m in members]))
    feature = np.r_[healthy_logf + np.log(factor), current_logf - healthy_logf]
    data.global_features = torch.cat((data.global_features, torch.as_tensor(feature[None, :],
                                                          dtype=torch.float32)), dim=1)


def candidates(jacobian, target, k):
    """Positive OMP with re-fit over exactly k members, independent of model labels."""
    selected = []
    residual = target
    norm = np.linalg.norm(jacobian, axis=0)
    for _ in range(k):
        scores = np.divide(residual @ jacobian, norm, out=np.full_like(norm, -1e20), where=norm > 1e-10)
        scores[selected] = -np.inf
        selected.append(int(np.argmax(scores)))
        sub = jacobian[:, selected]
        seed = lsq_linear(sub, target, bounds=(0., MAX_DAMAGE)).x
        residual = target - sub @ seed
    return np.array(selected), seed


def solve_fe(fe, basis, whitening, target, chosen, initial, modal=False):
    mask = np.eye(fe.n)[:, chosen]

    def evaluate(x):
        value, jac = response_2d(fe, mask @ x, modal=modal, jacobian=True)
        return whitening.apply(value - basis) - target, whitening.apply(jac[:, chosen])

    optimum = least_squares(lambda x: evaluate(x)[0], initial, jac=lambda x: evaluate(x)[1],
                            bounds=(0., MAX_DAMAGE), max_nfev=MAX_FE_EVALS)
    return mask @ optimum.x, {"objective_sse": float(2 * optimum.cost),
                              "function_evaluations": int(optimum.nfev), "converged": bool(optimum.success)}


def forward_displacement(model, static, damage):
    graph = differentiable_forward_data(static, damage)
    return displacement_head(model, graph).ravel()


def displacement_head(model, graph):
    h = model.node_encoder(graph.x)
    for block in model.blocks:
        h = block(h, graph.edge_index, graph.edge_attr)
    return model.displacement_head(h) * graph.free_dof


@torch.no_grad()
def surrogate_signatures(model, static, free, whitening):
    # One-sided finite changes avoid a choice of subgradient at zero damage.
    vectors = torch.eye(static["n_members"]) * .15
    base = forward_displacement(model, static, torch.zeros(static["n_members"]))[free].numpy()
    columns = []
    for batch in vectors.split(16):
        graphs = [differentiable_forward_data(static, damage) for damage in batch]
        combined = Batch.from_data_list(graphs)
        u = displacement_head(model, combined).numpy().reshape(len(batch), -1)[:, free]
        columns.append((u - base).T / .15)
    return whitening.apply(np.concatenate(columns, axis=1) * static["displacement_scale"])


def solve_surrogate_displacement(model, static, free, whitening, target, chosen, initial):
    """Frequency-free forward path, initialized from a displacement-only fit."""
    ft = lambda a: torch.as_tensor(a, dtype=torch.float32)
    mask = ft(np.eye(static["n_members"])[:, chosen])
    with torch.no_grad():
        baseline = forward_displacement(model, static, ft(np.zeros(static["n_members"])))[free]
    wt, q, y = ft(static["displacement_scale"] / whitening.sigma), ft(whitening.q), ft(target)

    def value_grad(x):
        depths = ft(x).requires_grad_(True)
        value = (forward_displacement(model, static, mask @ depths)[free] - baseline) * wt
        error = value - q @ (q.T @ value) - y
        cost = .5 * error.square().sum()
        grad, = torch.autograd.grad(cost, depths)
        return float(cost), grad.detach().numpy().astype(float)

    optimum = minimize(value_grad, initial, method="L-BFGS-B", jac=True,
                       bounds=[(0., MAX_DAMAGE)] * len(chosen), options={"maxiter": MAX_NN_ITER})
    seed_sse = 2 * value_grad(initial)[0]
    usable = 2 * optimum.fun <= seed_sse
    return ((mask.numpy() @ (optimum.x if usable else initial)),
            {"objective_sse": float(min(2 * optimum.fun, seed_sse)), "initial_sse": float(seed_sse),
             "function_evaluations": int(optimum.nfev + 1), "converged": bool(optimum.success),
             "retained_initial": not bool(usable)})


def direct_scores(model, checkpoint, graph):
    with torch.no_grad():
        out = apply_temperature(model(graph), checkpoint["config"]["features"]["states"],
                                checkpoint["temperature"])
    return out["damage_probability"].numpy(), out["expected_damage"].numpy()


def metrics_for_case(score, estimate, chosen, alarm, truth, ids, regions):
    top = chosen[np.argsort(-score[chosen], kind="stable")]
    targets = set(np.flatnonzero(truth))
    selected = set(top)
    found = len(targets & selected)
    true_regions = {int(regions[idx]) for idx in targets}
    offered_regions = {int(regions[idx]) for idx in top}
    sparse_estimate = np.zeros_like(estimate)
    sparse_estimate[top] = estimate[top]
    return {
        "online_reject": not alarm, "candidates": [ids[i] for i in top],
        "raw_topk_recall": (float(found / len(targets)) if targets else None),
        "effective_topk_recall": (float(found / len(targets) if alarm else 0.) if targets else None),
        "effective_all_targets": (alarm and targets <= selected) if targets else None,
        "effective_all_regions": (alarm and true_regions <= offered_regions) if targets else None,
        "ungated_candidate_field_mae": float(np.mean(np.abs(sparse_estimate - truth))),
        "ungated_true_member_mae": (float(np.mean(np.abs(sparse_estimate[list(targets)] - truth[list(targets)])))
                                     if targets else None),
    }


def run_2d():
    torch.set_num_threads(1)
    split = read(FROZEN)
    models = {name: load_checkpoint(FRAMEWORK / "runs" / path / "best.pt", "cpu")
              for name, path in CHECKPOINTS.items()}
    for model, _ in models.values():
        model.eval().requires_grad_(False)
    metadata = {
        name: {"file": f"{path}/best.pt",
               "training_cases": split["audit"][("probe30" if "probe30" in checkpoint["split_path"]
                                                 else "full") + "_train"]["case_count"],
               "temperature": checkpoint["temperature"],
               "uses_frequency_input": checkpoint["config"]["features"]["include_frequencies"]}
        for name, (model, checkpoint) in models.items() for path in [CHECKPOINTS[name]]
    }

    def set_up(ref):
        fe = planar(ref)
        by_channel = {}
        for channel, modal in (("displacement", False), ("joint", True)):
            weight = make_whitening(fe, 1, modal)
            base, jac = response_2d(fe, fe.zero, modal=modal, jacobian=True)
            by_channel[channel] = (weight, base, weight.apply(jac))
        return fe, by_channel

    calibration = {channel: [] for channel in ("displacement", "joint")}
    for row in split["health_calibration"]:
        cid = row["healthy_id"]
        ref = record(cid)
        fe, channels = set_up(ref)
        for channel, (weight, _, jac) in channels.items():
            modal_sigma = weight.sigma[len(fe.free):] if channel == "joint" else None
            _, _, target, _ = read_channel(ref, ref, fe, cid, weight.sigma[:len(fe.free)], modal_sigma)
            calibration[channel].append({"case_id": cid, "score": alarm_statistic(weight.apply(target), jac)})
    thresholds = {channel: upper_order_statistic([r["score"] for r in rows])
                  for channel, rows in calibration.items()}
    details = []
    for group in split["evaluation"]:
        ref = record(group["healthy_id"])
        fe, channels = set_up(ref)
        static, regions = static_parts(ref), planar_regions(fe)
        surrogate_jac = surrogate_signatures(models["forward_gnn_fw20"][0], static, fe.free,
                                             channels["displacement"][0])
        ranks = {channel: rank_summary(setup[2]) for channel, setup in channels.items()}
        for cid in group["case_ids"]:
            current = record(cid)
            online = {}
            for channel, (weight, base, jac) in channels.items():
                modal = channel == "joint"
                modal_sigma = weight.sigma[len(fe.free):] if modal else None
                u, h, target, frequencies = read_channel(
                    current, ref, fe, cid, weight.sigma[:len(fe.free)], modal_sigma)
                graph = displacement_graph(static, u, h)
                if modal:
                    add_frequency(graph, *frequencies, ref)
                whitened = weight.apply(target)
                score = alarm_statistic(whitened, jac)
                alarm = score > thresholds[channel]
                predictions = {}
                names = ("usrp_gnn", "paired_joint_probe30") if modal else ("usrp_gnn_disponly",)
                for name in names:
                    model, checkpoint = models[name]
                    values = direct_scores(model, checkpoint, graph)
                    order = np.argsort(-values[0], kind="stable")
                    predictions[name] = {str(k): (*values, order[:k], {}) for k in BUDGETS}
                for k in BUDGETS:
                    chosen, seed = candidates(jac, whitened, k)
                    estimate, convergence = solve_fe(fe, base, weight, whitened, chosen, seed, modal)
                    name = "exact_fe_joint" if modal else "exact_fe_static"
                    predictions.setdefault(name, {})[str(k)] = (estimate, estimate, chosen, convergence)
                    if not modal:
                        chosen, seed = candidates(surrogate_jac, whitened, k)
                        estimate, convergence = solve_surrogate_displacement(
                            models["forward_gnn_fw20"][0], static, fe.free, weight, whitened, chosen, seed)
                        predictions.setdefault("forward_gnn_fw20", {})[str(k)] = (
                            estimate, estimate, chosen, convergence)
                online[channel] = (score, alarm, predictions)
            truth = damage_vector(current, fe.member_ids)
            clean_u = (archive_u(current) - archive_u(ref)).ravel()[fe.free]
            clean_joint = np.r_[clean_u, archive_logf(current) - archive_logf(ref)]
            results = {"case_id": cid, "group": group["group"], "damage_count": int(np.count_nonzero(truth)),
                       "truth": {str(idx): float(d) for idx, d in zip(fe.member_ids, truth) if d}, "channels": {}}
            for channel, (weight, _, jac) in channels.items():
                score, alarm, predictions = online[channel]
                modal = channel == "joint"
                clean = clean_joint if modal else clean_u
                screening = classify(weight.apply(clean), jac, truth, regions,
                                     None if modal else np.linalg.norm(clean), MAX_DAMAGE)
                scored = {name: {k: {**metrics_for_case(s, est, chosen, alarm, truth, fe.member_ids, regions), **conv}
                                 for k, (s, est, chosen, conv) in budgets.items()}
                          for name, budgets in predictions.items()}
                results["channels"][channel] = {**screening, "alarm_score": score, "alarm": alarm,
                                                 "ranks": ranks[channel], "predictions": scored}
            details.append(results)
    return {"thresholds": thresholds, "calibration_scores": calibration, "checkpoints": metadata,
            "case_results": details, "candidate_budgets": list(BUDGETS),
            "max_nn_iterations": MAX_NN_ITER, "max_exact_fe_evaluations": MAX_FE_EVALS}
