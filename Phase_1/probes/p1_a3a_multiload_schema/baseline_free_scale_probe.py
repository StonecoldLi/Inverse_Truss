"""Synthetic scale symmetry and force-anchor diagnostics on gr1_01."""
from __future__ import annotations

import numpy as np

from neutral_load_combo_schema import raw_terms
from verify_multiload_three_way import SparseTruss


def measure_difference(actual, reference):
    return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


def scale_probe(record):
    if record["case_id"] != "gr1_01":
        raise ValueError("The no-baseline diagnostic is scoped to gr1_01")
    op = SparseTruss(record)
    factor = op.factor()
    basis = record["physics"]["basis"]
    variable = np.column_stack([op.force(raw_terms(case)) for case in basis[1:]])
    w0 = np.array([.8, .35, .15, .25, .1, .3])
    unknown = variable @ w0
    gravity = op.gravity()
    increment = .45 * variable[:, 1] + .6 * variable[:, 2]
    u0 = op.response(unknown[:, None], factor)["displacement"]
    strain0 = (op.b @ u0) / op.length[:, None]
    results = {}
    for c in (.125, .5, 1.5, 2., 3., 8.):
        u = op.response(c * unknown[:, None], op.factor(c), c)["displacement"]
        strain = (op.b @ u) / op.length[:, None]
        results[str(c)] = {"u_relative_l2": measure_difference(u, u0),
                           "kinematic_strain_relative_l2": measure_difference(strain, strain0)}

    response = op.response(np.column_stack((unknown, variable, gravity, increment)), factor)
    u = response["displacement"]
    strain = (op.b @ u) / op.length[:, None]
    r = response["reaction"]
    # Independent synthetic channel noise, held fixed across the four scenarios.
    def sigma(values, fraction):
        return float(fraction * np.linalg.norm(values) / np.sqrt(len(values)))
    sig_u = sigma(u[op.free, 0], .02)
    sig_e = sigma(strain[:, 0], .02)
    sig_r = sigma(r[op.fixed, 0], .05)
    sig_inc = sigma(u[op.free, -1], .02)

    def static_observations(column):
        return np.concatenate((u[op.free, column] / sig_u, strain[:, column] / sig_e), axis=0)

    nuisance = static_observations(slice(1, 7))
    gravity_column = static_observations(7)
    static_zero = np.zeros(nuisance.shape[0])
    reaction_rows = np.column_stack((r[op.fixed, 0], r[op.fixed, 1:7])) / sig_r
    increment_rows = np.column_stack((-u[op.free, -1], np.zeros((len(op.free), 6)))) / sig_inc
    designs = {
        "unanchored_displacement_and_strain": np.column_stack((static_zero, nuisance)),
        "verified_nonabsorbed_self_weight": np.column_stack((-gravity_column, nuisance)),
        "measured_support_reactions": np.vstack((np.column_stack((static_zero, nuisance)), reaction_rows)),
        "second_stage_known_load_increment": np.vstack((np.column_stack((static_zero, nuisance)), increment_rows)),
    }
    broad_std, prior_std, nuisance_prior_std = .70, .35, 1.
    width = lambda std: float(2 * 1.959963984540054 * std)
    broad_width, prior_width = width(broad_std), width(prior_std)
    diagonals = np.array([prior_std, *([nuisance_prior_std] * 6)])
    scenarios = {}
    step = 1e-5
    for name, jac in designs.items():
        information = jac.T @ jac
        singular = np.linalg.svd(jac, compute_uv=False)
        gauge_column = jac[:, 0]
        other = jac[:, 1:]
        profiled = gauge_column - other @ np.linalg.lstsq(other, gauge_column, rcond=None)[0]
        covariance = np.linalg.inv(information + np.diag(diagonals ** -2))
        post_width = width(np.sqrt(covariance[0, 0]))
        # Recompute scale sensitivity by re-solving at +h and -h.
        def observe(s):
            c = np.exp(s)
            actions = c * unknown
            if name == "verified_nonabsorbed_self_weight":
                actions = actions + gravity
            loads = np.column_stack((actions, increment))
            values = op.response(loads, op.factor(c), c)
            us = values["displacement"]
            eps = (op.b @ us[:, 0]) / op.length
            stack = [us[op.free, 0] / sig_u, eps / sig_e]
            if name == "measured_support_reactions":
                stack.append(values["reaction"][op.fixed, 0] / sig_r)
            if name == "second_stage_known_load_increment":
                stack.append(us[op.free, 1] / sig_inc)
            return np.concatenate(stack)
        numerical = (observe(step) - observe(-step)) / (2 * step)
        scenarios[name] = {
            "likelihood_fisher_min_eigenvalue": float(singular[-1] ** 2),
            "likelihood_fisher_eigenvalues_ascending": (singular[::-1] ** 2).tolist(),
            "likelihood_rank": int(np.linalg.matrix_rank(jac)),
            "unanchored_scale_direction_rayleigh": float(gauge_column @ gauge_column),
            "profiled_likelihood_scale_information": float(profiled @ profiled),
            "scale_jacobian_central_difference_relative_l2": float(
                np.linalg.norm(numerical - gauge_column) / max(1., np.linalg.norm(gauge_column))
            ),
            "prior_only_broad_95_width_log_scale": broad_width,
            "prior_only_informative_95_width_log_scale": prior_width,
            "prior_only_fraction_width_removed_vs_broad": 1 - prior_width / broad_width,
            "likelihood_plus_prior_local_95_width_log_scale": post_width,
            "posterior_to_informative_prior_width_ratio": post_width / prior_width,
            "fraction_width_removed_by_likelihood_given_prior": 1 - post_width / prior_width,
        }
    projected_gravity = gravity[op.free] - variable[op.free] @ np.linalg.lstsq(
        variable[op.free], gravity[op.free], rcond=None)[0]
    projected_obs = gravity_column - nuisance @ np.linalg.lstsq(nuisance, gravity_column, rcond=None)[0]
    return {
        "case_id": record["case_id"], "truth": {"c": 1., "w0": w0.tolist(), "unknown_basis": [case["id"] for case in basis[1:]]},
        "parameterization": "s=log(c), K=exp(s)*K0, F_unknown=exp(s)*F_basis*(w0+eta)",
        "fixed_increment": {"W+X": .45, "W-X": .6},
        "node_dof_observations": int(len(op.free)), "strain_observations": len(strain0),
        "support_reaction_observations": int(len(op.fixed)),
        "whitening_sigma": {"displacement_m": sig_u, "strain": sig_e, "reaction_n": sig_r,
                            "increment_displacement_m": sig_inc},
        "self_weight_model_mass_kg": float(op.mass.sum()),
        "self_weight_unabsorbed_free_force_fraction": float(np.linalg.norm(projected_gravity) / np.linalg.norm(gravity[op.free])),
        "self_weight_unabsorbed_whitened_observation_fraction": float(np.linalg.norm(projected_obs) / np.linalg.norm(gravity_column)),
        "invariance": results,
        "priors": {"log_scale_broad_std": broad_std, "log_scale_informative_std": prior_std,
                   "relative_load_amplitude_std": nuisance_prior_std, "interval_level": .95},
        "scenarios": scenarios,
    }
