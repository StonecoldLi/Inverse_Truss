"""Fixed-budget graph surrogates, post-freeze extrapolation, and offline derivative scoring."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import platform
import subprocess
import sys
from time import perf_counter

from physics_loss_sanity import (
    A1, A3, FIELDS, HERE, PYTHON, RESIDUALS, THREADS, SparseTruss, exact_response, exact_timing, gate,
    load_vector, normalize_load, read_json, require_environment, residuals, sha, write_json,
)
from seal_extrapolation_geom import (
    ARCHIVES, BATCH_SIZE, CASES, EPOCHS, L0_RECORDS, L1_MARGIN, MANIFEST, MAX_ARM_SECONDS, PLAN, PREFLIGHT,
    SEALED, SEED, verify_isolation,
)
from neutral_load_combo_schema import DOFS, raw_terms, state_from
from verify_multiload_three_way import combo_terms
from verify_sensitivity_clean import DELTAS, FD_STEP, compare, describe, displacement_target
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import torch
from torch import nn

ARMS = ("Arm-0", "Arm-1", "Arm-2")
MODULUS_LOSS = "axial_modulus_loss"
WIDTH = 32
LAYERS = 4
LR = .003
LAMBDA_EQ = .1
OMEGA = 1 / 6
COMBO = "C06"
REPEATS = 21
FREEZE = HERE / "frozen_checkpoints.json"
REVIEW = HERE / "post_review_revision.json"


def checkpoint(arm):
    return HERE / f"{arm.lower()}.pt"


def setup():
    require_environment()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)


def verify_plan(*, evaluation=False):
    plan = read_json(PLAN)
    assert sha(L0_RECORDS) == plan["l0_sha256"]
    assert sha(PREFLIGHT) == plan["preflight_sha256"]
    sources = plan["source_sha256"]
    if evaluation and REVIEW.exists():
        revision = read_json(REVIEW)
        for path in (PLAN, FREEZE, MANIFEST, L0_RECORDS, PREFLIGHT):
            assert sha(path) == revision["original_sha256"][path.name]
        assert sources == {name: revision["original_sha256"][name] for name in sources}
        assert revision["updated_source_sha256"].keys() <= sources.keys()
        sources = sources | revision["updated_source_sha256"]
    assert all(sha(HERE / name) == value for name, value in sources.items())
    return plan


def verify_freeze():
    plan = verify_plan(evaluation=True)
    freeze = read_json(FREEZE)
    assert freeze["plan_sha256"] == sha(PLAN)
    assert set(freeze["arms"]) == set(ARMS)
    for arm in ARMS:
        assert sha(checkpoint(arm)) == freeze["arms"][arm]["sha256"]
    return plan, freeze


@dataclass(frozen=True)
class Graph:
    a: torch.Tensor
    b: torch.Tensor
    unit: torch.Tensor
    length_ratio: torch.Tensor
    nominal_k: torch.Tensor
    reference_k: torch.Tensor
    mask: torch.Tensor
    degree: torch.Tensor

    @classmethod
    def from_operator(cls, op, device, dtype):
        return cls.from_arrays(op.xyz, op.ends, op.length, op.ea_over_l, op.fixed, device, dtype)

    @classmethod
    def from_arrays(cls, xyz, ends, lengths, stiffness, fixed, device, dtype):
        def tensor(x):
            return torch.as_tensor(x, device=device, dtype=dtype)

        a, b = ends.T
        reference = np.median(stiffness)
        mask = np.ones(xyz.size)
        mask[fixed] = 0.
        return cls(torch.as_tensor(a, device=device), torch.as_tensor(b, device=device),
                   tensor((xyz[b] - xyz[a]) / lengths[:, None]),
                   tensor(lengths / np.median(lengths)), tensor(stiffness / reference),
                   tensor(reference), tensor(mask.reshape(-1, 3)),
                   tensor(np.bincount(ends.ravel(), minlength=len(xyz)).reshape(-1, 1)))

    def scatter(self, edge):
        target = edge.new_zeros((edge.shape[0], len(self.mask), edge.shape[-1]))
        return target.index_add(1, self.a, -edge).index_add(1, self.b, edge)

    def stiffness_action(self, u, k):
        axial = ((u[:, self.b] - u[:, self.a]) * self.unit).sum(dim=-1) * k
        return self.scatter(axial.unsqueeze(-1) * self.unit), axial

    def diagonal(self, k):
        edge = k.unsqueeze(-1) * self.unit.square()
        target = edge.new_zeros((edge.shape[0], len(self.mask), 3))
        diagonal = target.index_add(1, self.a, edge).index_add(1, self.b, edge)
        return diagonal.masked_fill(self.mask == 0, 1.)


def mlp(in_features, out_features):
    return nn.Sequential(nn.Linear(in_features, WIDTH), nn.SiLU(), nn.Linear(WIDTH, out_features))


class CouplingNet(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.node = mlp(7, WIDTH)
        self.message = nn.ModuleList(mlp(2 * WIDTH + 6, WIDTH) for _ in range(LAYERS))
        self.update = nn.ModuleList(mlp(2 * WIDTH, WIDTH) for _ in range(LAYERS))
        self.nodal = mlp(WIDTH, 6)
        self.axial = mlp(2 * WIDTH + 6, 1)

    def predict_network(self, g, load, k, damage):
        count = load.shape[0]
        a, b = g.a, g.b
        node = self.node(torch.cat((load, g.mask.expand(count, -1, -1),
                                    (g.degree / 12).expand(count, -1, -1)), dim=-1))
        scalar = torch.stack((g.length_ratio.expand_as(k), k.log(), damage), dim=-1)
        direction = g.unit.expand(count, -1, -1)
        forward = torch.cat((scalar, direction), dim=-1)
        reverse = torch.cat((scalar, -direction), dim=-1)
        features = torch.cat((forward, reverse), dim=1)
        src, dst = torch.cat((a, b)), torch.cat((b, a))
        for message, update in zip(self.message, self.update, strict=True):
            m = message(torch.cat((node[:, src], node[:, dst], features), dim=-1))
            aggregate = torch.zeros_like(node).index_add(1, dst, m) / g.degree
            node = node + update(torch.cat((node, aggregate), dim=-1))
        u, r = self.nodal(node).chunk(2, dim=-1)
        u, r = u * g.mask, r * (1 - g.mask)
        both = self.axial(torch.cat((node[:, src], node[:, dst], features), dim=-1)).squeeze(-1)
        n = (both[:, :len(a)] + both[:, len(a):]) * .5
        return u, n, r

    def correct(self, g, load, k, output):
        u, n, r = output
        internal, _ = g.stiffness_action(u, k)
        du = OMEGA * (load - internal) * g.mask / g.diagonal(k)
        d_internal, dn = g.stiffness_action(du, k)
        return u + du, n + dn, r + d_internal * (1 - g.mask)

    def in_units(self, g, scale, output):
        u, n, r = output
        return u * scale / g.reference_k, n * scale.squeeze(-1), r * scale

    def forward(self, g, force, damage):
        load, scale = normalize_load(force)
        k = g.nominal_k * (1 - damage)
        output = self.predict_network(g, load, k, damage)
        if self.arm == "Arm-2":
            output = self.correct(g, load, k, output)
        return self.in_units(g, scale, output)


def loss_for(net, graph, force, damage, labels):
    output = net(graph, force, damage)
    errors = []
    for prediction, label in zip(output, labels, strict=True):
        p = prediction.flatten(1)
        y = label.flatten(1)
        errors.append(((p-y).square().sum(1) / y.square().sum(1).clamp_min(1e-18)).mean())
    loss = torch.stack(errors).mean()
    if net.arm == "Arm-1":
        load, scale = normalize_load(force)
        u = output[0] * graph.reference_k / scale.masked_fill(scale == 0, 1.0)
        internal, _ = graph.stiffness_action(u, graph.nominal_k * (1 - damage))
        free = graph.mask
        delta = ((internal - load) * free).flatten(1).norm(dim=1)
        balance = (delta / (load * free).flatten(1).norm(dim=1).clamp_min(1e-12)).mean()
        loss = loss + LAMBDA_EQ * balance
    return loss


def with_damage(record, member_index, ratio):
    member = record["model"]["members"][member_index]["id"]
    return {**record, "state": state_from([{"member_id": member, "mechanism": MODULUS_LOSS, "ratio": float(ratio)}])}


def make_cases(record):
    role = record["split_role"]
    partition, number = (2, 1) if role == "test" else (1, int(record["case_id"].split("_")[-1]))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, partition, number]))
    op = SparseTruss(record)
    basis = np.array([op.force(raw_terms(row)) for row in record["physics"]["basis"]])
    base_factor = op.factor()
    rows = []
    for i in range(CASES[role]):
        if i == 0:
            force = load_vector(op, record, COMBO)
        elif role != "train":
            combo = record["physics"]["combinations"][(i-1) % 20]
            force = load_vector(op, record, combo["id"]) * rng.uniform(.65, 1.35)
        else:
            c = rng.uniform(.0, 1., len(basis))
            c[0] += .5
            c[2:6] *= .65
            force = (c @ basis) * rng.uniform(.65, 1.35)
        damage = np.zeros(len(op.ends))
        member_index = None
        if i % 4:
            member_index = int(rng.integers(len(op.ends)))
            ratio = rng.uniform(.05, .40)
            damage[member_index] = ratio
            damaged_op = SparseTruss(with_damage(record, member_index, ratio))
            exact = exact_response(damaged_op, force)
        else:
            damaged_op = op
            exact = exact_response(op, force, base_factor)
        check = gate(damaged_op, force, exact)
        rows.append((force, damage, exact, check, member_index))
    return op, rows


def pack(rows, device, dtype):
    forces, damage, exact, _, _ = zip(*rows, strict=True)
    n = len(rows)
    arrays = [np.stack(forces).reshape(n, -1, 3), np.stack(damage),
              np.stack([row["displacement"] for row in exact]).reshape(n, -1, 3),
              np.stack([row["axial"] for row in exact]), np.stack([row["reaction"] for row in exact]).reshape(n, -1, 3)]
    return [torch.as_tensor(array, device=device, dtype=dtype) for array in arrays]


def train(arm):
    start = perf_counter()
    if FREEZE.exists() or checkpoint(arm).exists():
        raise FileExistsError("The arm's fixed training budget has already been used")
    verify_plan()
    records = read_json(L0_RECORDS)
    assert {record["split_role"] for record in records} == {"train", "validation"}
    if not torch.cuda.is_available():
        raise RuntimeError("Fixed screening plan uses one CUDA card")
    device, dtype = torch.device("cuda:0"), torch.float32
    net = CouplingNet(arm).to(device)
    # The CUDA allocator must exist before resetting its peak counters.
    torch.cuda.reset_peak_memory_stats(device)
    optim = torch.optim.Adam(net.parameters(), lr=LR)
    datasets = {role: [] for role in ("train", "validation")}
    for record in records:
        op, rows = make_cases(record)
        datasets[record["split_role"]].append((Graph.from_operator(op, device, dtype), pack(rows, device, dtype)))
    order = np.random.default_rng(SEED)
    history = []
    for _ in range(EPOCHS):
        net.train()
        batches = [(i, idx) for i in range(len(datasets["train"])) for idx in
                   np.split(order.permutation(CASES["train"]), CASES["train"] // BATCH_SIZE)]
        losses = []
        for step in order.permutation(len(batches)):
            if perf_counter() - start >= MAX_ARM_SECONDS - 3:
                raise TimeoutError(f"{arm} exceeded fixed screening time")
            i, ids = batches[step]
            graph, data = datasets["train"][i]
            indices = torch.as_tensor(ids, device=device)
            f, d, *y = [x.index_select(0, indices) for x in data]
            optim.zero_grad(set_to_none=True)
            loss = loss_for(net, graph, f, d, y)
            loss.backward()
            optim.step()
            losses.append(loss.detach())
        net.eval()
        with torch.no_grad():
            validations = [loss_for(net, g, f, d, y) for g, (f, d, *y) in datasets["validation"]]
        history.append({"updates": len(batches), "train_objective": torch.stack(losses).mean().item(),
                        "validation_objective_diagnostic_only": torch.stack(validations).mean().item()})
    torch.cuda.synchronize(device)
    stats = {"epochs": history, "training_wall_s": perf_counter() - start,
             "parameters": sum(p.numel() for p in net.parameters()),
             "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
             "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
             "gpu": torch.cuda.get_device_name(device), "training_precision": str(dtype)}
    if not all(np.isfinite(p.detach().cpu().numpy()).all() for p in net.parameters()):
        raise ValueError(f"Non-finite trained parameters in {arm}")
    torch.save({"weights": net.cpu().state_dict(), "training": stats}, checkpoint(arm))
    print(f"{arm} finished {sum(e['updates'] for e in history)} updates in {stats['training_wall_s']:.2f} s", flush=True)


def train_all():
    verify_plan()
    if FREEZE.exists() or any(checkpoint(arm).exists() for arm in ARMS):
        raise FileExistsError("Fixed one-run budget already started")
    arms = {}
    for arm in ARMS:
        start = perf_counter()
        subprocess.run([str(PYTHON), "-B", str(__file__), "train-arm", arm], cwd=HERE,
                       timeout=MAX_ARM_SECONDS, check=True)
        wall = perf_counter() - start
        if wall > MAX_ARM_SECONDS:
            raise TimeoutError(f"{arm} exceeded the end-to-end time limit")
        state = torch.load(checkpoint(arm), weights_only=True, map_location="cpu")
        arms[arm] = {"sha256": sha(checkpoint(arm)), "end_to_end_s": wall, **state["training"]}
    write_json(FREEZE, {"plan_sha256": sha(PLAN), "arms": arms})


def load_models():
    models = {}
    for arm in ARMS:
        model = CouplingNet(arm)
        state = torch.load(checkpoint(arm), weights_only=True, map_location="cpu")
        model.load_state_dict(state["weights"])
        models[arm] = model.double().eval().requires_grad_(False)
    return models


def split_rows(record, op, rows, models):
    graph = Graph.from_operator(op, "cpu", torch.float64)
    force, damage, *_ = pack(rows, "cpu", torch.float64)
    neural = {arm: [array.numpy() for array in net(graph, force, damage)] for arm, net in models.items()}
    results = {arm: [] for arm in ("Exact-FE", *ARMS)}
    for i, (f, d, exact, check, member_index) in enumerate(rows):
        instance = op if member_index is None else SparseTruss(with_damage(record, member_index, d[member_index]))
        predictions = {"Exact-FE": exact, **{
            arm: dict(zip(FIELDS, (array[i].ravel() for array in neural[arm]), strict=True)) for arm in ARMS}}
        for arm, prediction in predictions.items():
            present = {"displacement": op.free, "axial": slice(None), "reaction": op.fixed}
            truth, error = {}, {}
            for key, ids in present.items():
                truth[key] = exact[key][ids]
                error[key] = prediction[key][ids] - truth[key]
            results[arm].append({
                "case": f"{record['case_id']}/{i:03d}", "member_index_zero_based": member_index,
                "severity": None if member_index is None else float(d[member_index]),
                "residuals": check if arm == "Exact-FE" else residuals(instance, f, prediction, exact["axial"]),
                "error_square_sum": {k: float(np.dot(e, e)) for k, e in error.items()},
                "exact_square_sum": {k: float(np.dot(e, e)) for k, e in truth.items()},
                "entries": {k: len(e) for k, e in error.items()},
                "healthy_bias_xyz_sum_m": (prediction["displacement"] - exact["displacement"])
                .reshape(-1, 3).sum(axis=0).tolist() if member_index is None else None,
                "healthy_free_entries_xyz": graph.mask.sum(dim=0).int().tolist() if member_index is None else None,
            })
    return results


def summarize(rows):
    scores = {}
    for key in FIELDS:
        err = sum(row["error_square_sum"][key] for row in rows)
        exact = sum(row["exact_square_sum"][key] for row in rows)
        scores[key] = {"rmse": float(np.sqrt(err / sum(row["entries"][key] for row in rows))),
                       "relative_l2": float(np.sqrt(err / exact))}
    healthy = [row for row in rows if row["member_index_zero_based"] is None]
    healthy_bias = np.sum([row["healthy_bias_xyz_sum_m"] for row in healthy], axis=0)
    healthy_counts = np.sum([row["healthy_free_entries_xyz"] for row in healthy], axis=0)
    return {**scores, "cases": len(rows), "healthy_cases": len(healthy),
            "healthy_loaded_displacement_rmse_m": float(np.sqrt(
                sum(row["error_square_sum"]["displacement"] for row in healthy) /
                sum(row["entries"]["displacement"] for row in healthy))),
            "healthy_loaded_signed_xyz_bias_m": (healthy_bias / healthy_counts).tolist(),
            "healthy_loaded_relative_l2": float(np.sqrt(
                sum(row["error_square_sum"]["displacement"] for row in healthy) /
                sum(row["exact_square_sum"]["displacement"] for row in healthy))),
            "residual_max": {k: max(row["residuals"][k] for row in rows) for k in RESIDUALS},
            "residual_median": {k: float(np.median([row["residuals"][k] for row in rows])) for k in RESIDUALS}}


def exact_gradient(op, force, point, low, high):
    """Analytic tangent and finite displacement change for each independent rod perturbation."""
    factor = op.factor()
    bf = op.b[:, op.free]
    direction = factor.solve(np.asfortranarray(bf.T.toarray()))
    leverage = op.ea_over_l * np.sum(bf.toarray().T * direction, axis=0)
    u0 = exact_response(op, force, factor)["displacement"]
    base = direction * (op.ea_over_l * (op.b @ u0))
    tangent = base / (1 - point * leverage)**2
    # Closed-form endpoint difference, avoiding subtraction of two nearly equal displacement vectors.
    increment = (high - low) * base / ((1 - low * leverage) * (1 - high * leverage))
    return u0[op.free], tangent.T, increment.T


def derivative_checks(record, op, models, point):
    force = load_vector(op, record, COMBO)
    h = DELTAS[0] if point == 0 else FD_STEP
    low, high = max(0, point-h), point+h
    width = high - low
    healthy, tangent, fe_delta = exact_gradient(op, force, point, low, high)
    floor = max(1e-12, 1e-8 * float(np.linalg.norm(healthy)))
    graph = Graph.from_operator(op, "cpu", torch.float64)
    force_t = torch.from_numpy(force.reshape(1, -1, 3))
    m = len(op.ends)
    ids = np.unique(np.linspace(0, m-1, 3, dtype=int))
    estimates = {"Exact-FE": fe_delta}
    audits = {arm: [] for arm in estimates}
    exact_increment_audit = []

    for j in ids:
        base_op = op if low == 0 else SparseTruss(with_damage(record, j, low))
        plus_op = SparseTruss(with_damage(record, j, high))
        u0 = exact_response(base_op, force)["displacement"][op.free]
        u1 = exact_response(plus_op, force)["displacement"][op.free]
        delta = u1 - u0
        fd = delta / width
        audits["Exact-FE"].append(float(
            np.linalg.norm(tangent[j]-fd) / max(np.linalg.norm(tangent[j]), 1e-15)))
        exact_increment_audit.append(float(np.linalg.norm(fe_delta[j] - delta)))

    for arm, net in models.items():
        def free_response(d):
            target_force = force_t.expand(len(d), -1, -1)
            return net(graph, target_force, d)[0].reshape(len(d), -1)[:, op.free]

        tally = []
        with torch.no_grad():
            base = free_response(torch.zeros((1, m), dtype=torch.float64)) if low == 0 else None
            for batch in np.array_split(np.arange(m), (m+15)//16):
                direction = torch.zeros((len(batch), m), dtype=torch.float64)
                direction[torch.arange(len(batch)), batch] = 1.
                second = base if low == 0 else free_response(low * direction)
                tally.append((free_response(high * direction)-second).numpy())
        estimates[arm] = np.concatenate(tally)
        audits[arm] = []
        for j in ids:
            direction = torch.zeros((1, m), dtype=torch.float64)
            direction[0, j] = 1.
            _, jvp = torch.autograd.functional.jvp(free_response, point * direction, direction)
            d = jvp[0].numpy()
            fd = estimates[arm][j] / width
            audits[arm].append(float(np.linalg.norm(d-fd) / max(np.linalg.norm(d), 1e-15)))

    strongest = int(np.argmax(np.linalg.norm(tangent, axis=1)))
    reference = exact_response(SparseTruss(with_damage(record, strongest, .1)), force)["displacement"][op.free]
    target, eligibility = displacement_target(healthy, reference)
    return {arm: {**compare(fe_delta, value, target, floor, eligibility["eligible"]), "floor_displacement_m": floor,
                  "fe_displacement_change_l2_m": np.linalg.norm(fe_delta, axis=1).tolist(),
                  "fd_step": h, "fd_interval_width": width, "fd_audit_relative_errors": audits[arm],
                  "fe_endpoint_audit_absolute_m": exact_increment_audit, "fd_audit_member_indices": ids.tolist(),
                  "target": eligibility} for arm, value in estimates.items()}


def aggregate_gradients(by_mother):
    summary = {}
    for arm in ("Exact-FE", *ARMS):
        summary[arm] = {}
        for point in ("healthy_right", "interior_0.10_central"):
            part = [points[point][arm] for points in by_mother.values()]
            summary[arm][point] = {
                "cosine": describe([x for row in part for x in row["cos"]]),
                "amplitude_ratio": describe([x for row in part for x in row["amplitude_ratio_nn_over_fe"]]),
                "fe_below_floor": sum(row["fe_below_floor"] for row in part),
                "candidate_below_floor": sum(row["nn_below_floor"] for row in part),
                "max_fd_audit_relative_error": max(x for row in part for x in row["fd_audit_relative_errors"]),
            }
    return summary


def timing_distribution(rows, columns):
    return {"unit": "s", "repeats": len(rows), "warmups": 3, "raw": rows, "columns": columns,
            "median": dict(zip(columns, np.median(rows, axis=0).tolist(), strict=True)),
            "p90": dict(zip(columns, np.quantile(rows, .9, axis=0).tolist(), strict=True))}


def neural_timing(record, net):
    rows = []
    for i in range(REPEATS + 3):
        # Start from the same neutral record and load as the cold Exact-FE path.
        t0 = perf_counter()
        model = record["model"]
        indices = {node["id"]: i for i, node in enumerate(model["nodes"])}
        xyz = np.array([node["xyz_m"] for node in model["nodes"]])
        members = model["members"]
        ends = np.array([[indices[node] for node in edge["endpoints"]] for edge in members])
        lengths = np.linalg.norm(xyz[ends[:, 1]] - xyz[ends[:, 0]], axis=1)
        stiffness = np.array([edge["nominal_area"] * edge["nominal_modulus"] for edge in members]) / lengths
        fixed = [3 * indices[r["node"]] + DOFS.index(r["dof"]) for r in model["restraints"]]
        graph = Graph.from_arrays(xyz, ends, lengths, stiffness, fixed, "cpu", torch.float64)
        t1 = perf_counter()
        case, = (row for row in record["physics"]["combinations"] if row["id"] == COMBO)
        force = np.zeros_like(xyz)
        for node, dof, value in combo_terms(record, case):
            force[indices[node], DOFS.index(dof)] += value
        f = torch.from_numpy(force[None])
        load, scale = normalize_load(f)
        damage = torch.zeros((1, len(ends)), dtype=torch.float64, requires_grad=True)
        k = graph.nominal_k * (1 - damage)
        t2 = perf_counter()
        uls = net.predict_network(graph, load, k, damage)
        t3 = perf_counter()
        if net.arm == "Arm-2":
            uls = net.correct(graph, load, k, uls)
        t4 = perf_counter()
        u, _, _ = net.in_units(graph, scale, uls)
        t5 = perf_counter()
        grad, = torch.autograd.grad(u.sum() / np.sqrt(xyz.size), damage)
        t6 = perf_counter()
        if not torch.isfinite(grad).all():
            raise ValueError("Non-finite neural gradient")
        if i >= 3:
            rows.append((t1-t0, t2-t1, t3-t2, (t4-t3) if net.arm == "Arm-2" else 0.0,
                         t5-t4, t6-t5, t5-t0, t6-t0))
    return timing_distribution(rows, ("assembly_graph_s", "rhs_normalize_s", "network_s", "physics_s",
                                     "dimensional_recovery_s", "backward_s", "forward_chain_s", "full_chain_s"))


def route(scores, gradients):
    l1 = scores["L1"]
    gradient = gradients["L1"]
    cos = gradient["Arm-1"]["interior_0.10_central"]["cosine"]["median"]
    gain = {field: 1 - l1["Arm-1"][field]["rmse"] / l1["Arm-0"][field]["rmse"]
            for field in ("displacement", "axial")}
    improves = all(x >= L1_MARGIN for x in gain.values())
    neutral_checks = []
    for split, split_scores in scores.items():
        for field in FIELDS:
            values = [split_scores[arm][field]["relative_l2"] for arm in ARMS]
            neutral_checks.append(max(values)-min(values) <= L1_MARGIN * max(values))
        health = [split_scores[arm]["healthy_loaded_relative_l2"] for arm in ARMS]
        neutral_checks.append(max(health)-min(health) <= L1_MARGIN * max(health))
        for field in RESIDUALS:
            rs = [split_scores[arm]["residual_median"][field] for arm in ARMS]
            neutral_checks.append(max(rs)-min(rs) <= L1_MARGIN * max(rs))
        for point in ("healthy_right", "interior_0.10_central"):
            cs = [gradients[split][arm][point]["cosine"]["median"] for arm in ARMS]
            amps = [gradients[split][arm][point]["amplitude_ratio"]["median"] for arm in ARMS]
            neutral_checks.append(all(x is not None for x in cs) and max(cs)-min(cs) <= L1_MARGIN)
            neutral_checks.append(all(x is not None for x in amps) and max(amps)-min(amps) <= L1_MARGIN * max(amps))
    if all(neutral_checks):
        decision = "neutral"
    elif cos is None or cos < .90 or not improves:
        decision = "arm2_core_arm0_arm1_controls"
    elif cos < .95:
        decision = "transition_keep_arm1_arm2"
    else:
        decision = "strong_keep_arm1_arm2"
    return {"decision": decision, "arm1_l1_interior_gradient_cos": cos,
            "arm1_l1_rmse_improvement_vs_arm0": gain, "both_l1_rmse_improve": improves,
            "practical_margin": L1_MARGIN, "neutral_check_count": len(neutral_checks),
            "neutral_pass_count": sum(neutral_checks)}


def review_diagnostics(l0, sealed, arm2):
    # Regenerate the original deterministic case schedule without optimizer steps.
    loads = {"train": [], "validation": []}
    for record in l0:
        _, rows = make_cases(record)
        loads[record["split_role"]].extend(float(np.linalg.norm(row[0])) for row in rows)
    training_loads = {key: {"count": len(values), "zero_count": values.count(0.0),
                            "min_l2_n": min(values)} for key, values in loads.items()}
    if any(row["zero_count"] for row in training_loads.values()):
        raise ValueError("Original checkpoints need review because the pre-fix objective saw zero loads")

    op = SparseTruss(sealed)
    nodes = len(op.xyz)
    edges = np.concatenate((op.ends, op.ends[:, ::-1]))
    adjacency = csr_matrix((np.ones(len(edges)), edges.T), shape=(nodes, nodes))
    hops = shortest_path(adjacency, directed=False, unweighted=True)
    free_stiffness = op.k[op.free][:, op.free].toarray()
    spectrum = np.linalg.eigvalsh(free_stiffness)
    scale = np.sqrt(np.diag(free_stiffness))
    jacobi_spectrum = np.linalg.eigvalsh(free_stiffness / scale[:, None] / scale)
    force = load_vector(op, sealed, COMBO)
    graph = Graph.from_operator(op, "cpu", torch.float64)
    load, norm = normalize_load(torch.from_numpy(force.reshape(1, -1, 3)))
    damage = torch.zeros_like(graph.nominal_k).unsqueeze(0)
    gk = graph.nominal_k.unsqueeze(0)
    exact_axial = exact_response(op, force)["axial"]
    with torch.no_grad():
        before = arm2.predict_network(graph, load, gk, damage)
        after = arm2.correct(graph, load, gk, before)
        residual_pair = {}
        for key, fields in (("before", before), ("after", after)):
            response = dict(zip(FIELDS, (x.numpy().ravel() for x in arm2.in_units(graph, norm, fields)), strict=True))
            residual_pair[key] = residuals(op, force, response, exact_axial)
    return {
        "original_training_schedule_loads": training_loads,
        "l1_c06_healthy_arm2_same_weights_single_step_residuals": residual_pair,
        "l1_graph_diameter_hops": int(hops.max()),
        "l1_max_distance_to_axis_restraint_hops": {
            dof: int(hops[:, op.fixed[op.fixed % 3 == axis] // 3].min(axis=1).max())
            for axis, dof in enumerate(DOFS)},
        "l1_healthy_kff_cond_2": float(spectrum[-1] / spectrum[0]),
        "l1_healthy_jacobi_preconditioned_kff_cond_2": float(jacobi_spectrum[-1] / jacobi_spectrum[0]),
        "l1_healthy_jacobi_slowest_mode_one_step_factor": float(1 - OMEGA * jacobi_spectrum[0]),
    }


def evaluate():
    start = perf_counter()
    plan, freeze = verify_freeze()
    seal = read_json(MANIFEST)
    assert sha(SEALED) == seal["sha256"]
    assert sha(L0_RECORDS) == seal["l0_manifest_sha256"]
    l0 = read_json(L0_RECORDS)
    l1 = read_json(SEALED)
    if REVIEW.exists():
        assert sha(SEALED) == read_json(REVIEW)["original_sha256"][SEALED.name]
    archives = [read_json(A3 / f"{name}.json") for name in ARCHIVES]
    verify_isolation(l1, l0, archives)
    validation = [x for x in l0 if x["split_role"] == "validation"]
    # Finish all Exact-FE per-instance gates before any held-out neural prediction.
    partitions = {"L0": [(r, *make_cases(r)) for r in validation], "L1": [(l1, *make_cases(l1))]}
    models = load_models()
    scores, cases, derivatives, derivative_summary = {}, {}, {}, {}
    for split, entries in partitions.items():
        cases[split] = {arm: [] for arm in ("Exact-FE", *ARMS)}
        derivatives[split] = {}
        for record, op, rows in entries:
            with torch.no_grad():
                local = split_rows(record, op, rows, models)
            for arm, values in local.items():
                cases[split][arm].extend(values)
            derivatives[split][record["case_id"]] = {
                label: derivative_checks(record, op, models, point) for label, point in
                (("healthy_right", 0.), ("interior_0.10_central", .10))}
        derivative_summary[split] = aggregate_gradients(derivatives[split])
        scores[split] = {arm: summarize(values) for arm, values in cases[split].items()}
    timings = {}
    for tag, record in (("L0_first", validation[0]), ("L1_sealed", l1), ("archived_C06", archives[-1])):
        timings[tag] = {"case": record["case_id"], "combo": COMBO, "members": len(record["model"]["members"]),
                        "Exact-FE": timing_distribution(exact_timing(record, COMBO, REPEATS),
                                                       ("assembly_rhs_s", "decomposition_s", "solve_recovery_s",
                                                        "adjoint_s", "forward_chain_s", "full_chain_s"))}
        # The archive is a timing-only fixture and cannot affect the split metrics.
        for arm, net in models.items():
            timings[tag][arm] = neural_timing(record, net)
    env = {"python": sys.executable, "python_version": platform.python_version(), "pythonutf8": os.getenv("PYTHONUTF8"),
           "threads": {key: os.environ[key] for key in THREADS}, "torch_threads": torch.get_num_threads(),
           "torch_interop_threads": torch.get_num_interop_threads(), "platform": platform.platform(),
           "processor": platform.processor(), "numpy": np.__version__, "scipy": scipy.__version__,
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "cublas_workspace_config": os.getenv("CUBLAS_WORKSPACE_CONFIG")}
    review = {"revision_sha256": sha(REVIEW), **review_diagnostics(l0, l1, models["Arm-2"])} if REVIEW.exists() else None
    write_json(HERE / "metrics.json", {
        "environment": env, "plan": plan, "frozen_training": freeze, "manifest_sha256": sha(MANIFEST),
        "preflight": read_json(PREFLIGHT), "cases": cases, "scores": scores,
        "single_member_gradients": derivatives, "gradient_summary": derivative_summary, "timings": timings,
        "method": {"width": WIDTH, "message_layers": LAYERS, "learning_rate": LR, "lambda_eq": LAMBDA_EQ,
                   "richardson_omega": OMEGA, "arm2_exact_inner_solve": False, "arm2_factorization_count": 0,
                   "timing_device": "CPU float64, single thread", "training_device": "one CUDA card float32",
                   "checkpoint_policy": "fixed final epoch; validation diagnostic only",
                   "static_case_mechanism": MODULUS_LOSS, "external_load_fixed_for_derivative": True},
        "split_route": route(scores, derivative_summary), "evaluation_wall_s": perf_counter()-start,
        "post_review": review,
        "read_only_source_sha256": {str(path.relative_to(HERE.parent)): sha(path) for path in
                                   (A1 / "verify_sensitivity_clean.py", A3 / "neutral_load_combo_schema.py",
                                    A3 / "verify_multiload_three_way.py")},
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "train-arm", "evaluate"))
    parser.add_argument("arm", nargs="?", choices=ARMS)
    args = parser.parse_args()
    setup()
    if args.command == "train":
        train_all()
    elif args.command == "train-arm":
        train(args.arm)
    else:
        evaluate()


if __name__ == "__main__":
    main()
