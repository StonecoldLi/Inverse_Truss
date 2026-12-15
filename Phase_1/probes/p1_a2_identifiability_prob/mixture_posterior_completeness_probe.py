"""Top-K healthy-versus-damage mixture and the 3D measurement factorial."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from math import floor

import numpy as np
from axial_fe import AREA, MECHANISMS, MODES
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, logsumexp

from fair_rebenchmark_2d import upper_order_statistic
from freeze_clean_splits_2d import ROOT, SEED
from screen_observability import classify, rank_summary, replacement_distances, spatial_inputs

LOWER, DAMAGE_THRESHOLD, UPPER = 0., .05, .8
TOP_K = 5
CAL_N, EVAL_N = 120, 160
BOUNDARY_LEVELS = (.02, .04, .05, .06, .08)
BOUNDARY_N_PER_MECHANISM = 12
ALARM_MINIMUM_LOG_ODDS = 0.
CURVE_KNOTS = np.unique(np.r_[np.linspace(LOWER, UPPER, 17), BOUNDARY_LEVELS])
SEGMENTS = ((LOWER, DAMAGE_THRESHOLD), (DAMAGE_THRESHOLD, UPPER))
PROFILES = tuple(np.linspace(lower, upper, 65) for lower, upper in SEGMENTS)
PILOT = ROOT / "stage_3/3D_SpatialStructures/phase2/results/pilot"


def candidates_by_tangent(jacs, y, k):
    improvements = []
    for jac in jacs:
        ss = np.einsum("ij,ij->j", jac, jac)
        dot = y @ jac
        depth = np.clip(np.divide(dot, ss, out=np.zeros_like(dot), where=ss > 1e-20), LOWER, UPPER)
        improvements.append(2 * dot * depth - ss * depth ** 2)
    return np.argsort(-np.max(improvements, axis=0), kind="stable")[:k]


def discretize(depths, log_values):
    widths = np.diff(depths)
    weights = np.r_[widths[0], widths[:-1] + widths[1:], widths[-1]] / 2
    weights *= 1 / (UPPER - LOWER)
    log_mass = log_values + np.log(weights)
    evidence = logsumexp(log_mass)
    return float(evidence), np.exp(log_mass - evidence)


def log_standard_normal_interval(lower, upper):
    if lower >= 0:
        lower, upper = -upper, -lower
    log_hi, log_lo = log_ndtr(upper), log_ndtr(lower)
    return log_hi + np.log(-np.expm1(log_lo - log_hi))


@dataclass
class Conditional:
    log_evidence: float
    depths: np.ndarray
    masses: np.ndarray
    integration: str


@dataclass
class DepthPosterior:
    at_or_below_threshold: Conditional
    above_threshold: Conditional

    @property
    def log_evidence(self):
        return float(np.logaddexp(self.at_or_below_threshold.log_evidence, self.above_threshold.log_evidence))

    @property
    def integration(self):
        return "/".join(p.integration for p in (self.at_or_below_threshold, self.above_threshold))


class ResponseCurve:
    def __init__(self, depths, responses):
        self.spline = CubicSpline(depths, responses, axis=0)
        self.profiles = [(depths, self.spline(depths)) for depths in PROFILES]
        self.profile_norms = [np.einsum("ij,ij->i", response, response) for _, response in self.profiles]

    def integrate(self, y):
        # Both integrals use the full continuous prior density 1 / (UPPER - LOWER).
        return DepthPosterior(*(self.integrate_segment(y, depths, response, norm)
                                for (depths, response), norm in zip(self.profiles, self.profile_norms, strict=True)))

    def integrate_segment(self, y, profile, responses, norm):
        def ll(z):
            response = self.spline(z)
            return response @ y - .5 * np.sum(response ** 2, axis=-1)

        lower, upper = profile[0], profile[-1]
        rough = responses @ y - .5 * norm
        idx = int(np.argmax(rough))
        local = minimize_scalar(lambda z: -ll(z), bounds=(profile[max(idx - 1, 0)],
                                profile[min(idx + 1, len(profile) - 1)]), method="bounded",
                                options={"xatol": 1e-10})
        peak = max([float(local.x), lower, upper], key=ll)
        residual = self.spline(peak) - y
        tangent = self.spline(peak, 1)
        slope = float(residual @ tangent)
        curvature = float(tangent @ tangent + residual @ self.spline(peak, 2))
        laplace = None
        inner = np.empty(0)
        if curvature > 1e-10:
            scale = 1 / np.sqrt(curvature)
            center = peak - slope / curvature
            inner = np.clip(peak + scale * np.linspace(-9, 9, 129), lower, upper)
            l, u = (lower - center) / scale, (upper - center) / scale
            laplace = (ll(peak) + .5 * slope ** 2 / curvature + np.log(np.sqrt(2 * np.pi) * scale)
                       + log_standard_normal_interval(l, u) - np.log(UPPER - LOWER))
        edge = np.empty(0)
        if (peak == lower and slope > 0) or (peak == upper and slope < 0):
            edge = np.clip(peak + np.linspace(0, 24, 129) / slope, lower, upper)
        depths = np.unique(np.r_[np.linspace(lower, upper, 129), inner, edge, peak])
        grid, masses = discretize(depths, ll(depths))
        if laplace is None or not np.isfinite(laplace) or abs(laplace - grid) > .08:
            return Conditional(grid, depths, masses, "quadrature_fallback")
        return Conditional(float(laplace), depths, masses, "truncated_laplace")


def interval(atom, components):
    values = np.concatenate([np.array([0.]), *(post.depths for _, post in components)])
    masses = np.concatenate([np.array([max(0., atom)]), *(w * post.masses for w, post in components)])
    order = np.argsort(values, kind="stable")
    cdf = np.cumsum(masses[order])
    idx = np.searchsorted(cdf, [.025, .975], side="left")
    return values[order[np.minimum(idx, len(values) - 1)]].tolist()


class Mixture:
    """Joint posterior conditional on retaining M0 and the five screened members."""
    def __init__(self, layout, regions):
        self.layout, self.regions = layout, regions
        self.readouts = layout.readouts
        self.fe = self.readouts.fe
        self.jacs = [layout.jac(mechanism) for mechanism in MECHANISMS]
        self.cache = {}
        self.integrations = Counter()

    def curve(self, member, mechanism):
        key = member, mechanism
        if key not in self.cache:
            d = self.fe.zero.copy()
            responses = []
            for depth in CURVE_KNOTS:
                if depth == 0:
                    responses.append(np.zeros_like(self.layout.base))
                    continue
                d[member] = depth
                raw = self.readouts.raw(d, mechanism, member=member)
                responses.append(self.layout.delta(raw))
            self.cache[key] = ResponseCurve(CURVE_KNOTS, np.stack(responses))
        return self.cache[key]

    def infer(self, observation):
        chosen = candidates_by_tangent(self.jacs, observation, TOP_K)
        subs = [(int(member), mechanism, self.curve(int(member), mechanism).integrate(observation))
                for member in chosen for mechanism in MECHANISMS]
        self.integrations.update(part.integration for _, _, post in subs
                                 for part in (post.at_or_below_threshold, post.above_threshold))
        # Each component retains its full-universe prior weight before conditioning.
        log_healthy = np.log(.5)
        log_prior = np.log(.5 / (self.fe.n * len(MECHANISMS)))
        low = np.array([log_prior + post.at_or_below_threshold.log_evidence for _, _, post in subs])
        high = np.array([log_prior + post.above_threshold.log_evidence for _, _, post in subs])
        log_no_event = logsumexp(np.r_[log_healthy, low])
        log_event = logsumexp(high)
        normalizer = np.logaddexp(log_no_event, log_event)
        low_weights, high_weights = np.exp(low - normalizer), np.exp(high - normalizer)
        member_components = defaultdict(list)
        region_components = defaultdict(list)
        per_mechanism = []
        for (member, mechanism, post), below, above in zip(subs, low_weights, high_weights, strict=True):
            component = (below, above, post)
            member_components[member].append(component)
            region_components[self.regions[member]].append(component)
            per_mechanism.append({"member_id": self.fe.member_ids[member], "mechanism": mechanism,
                                  "probability_any_loss": float(below + above),
                                  "probability_exceeds_threshold": float(above), "integration": post.integration})

        def marginal(components):
            at_or_below = float(sum(below for below, _, _ in components))
            above_probability = float(sum(above for _, above, _ in components))
            any_loss = at_or_below + above_probability
            severity = [(weight, part) for below, above, post in components for weight, part in (
                (below, post.at_or_below_threshold), (above, post.above_threshold))]
            return {"probability_any_loss": any_loss, "probability_exceeds_threshold": above_probability,
                    "interval_95": interval(1 - any_loss, severity)}

        members = {self.fe.member_ids[j]: marginal(components) for j, components in member_components.items()}
        regions = {k: marginal(components) for k, components in region_components.items()}
        ranked = sorted(members, key=lambda j: (-members[j]["probability_exceeds_threshold"], j))
        return {
            "p_healthy": float(np.exp(log_healthy - normalizer)),
            "p_subthreshold_nonzero_loss": float(low_weights.sum()),
            "p_exceeds_threshold": float(np.exp(log_event - normalizer)),
            "log_alarm_odds": float(log_event - log_no_event),
            "max_member_probability": members[ranked[0]]["probability_exceeds_threshold"], "ranked_members": ranked,
            "members": members, "regions": regions, "components": per_mechanism,
        }


def online_decision(log_alarm_odds, max_member_probability, alarm_threshold, location_threshold):
    alarm = log_alarm_odds > alarm_threshold
    return alarm, not (alarm and max_member_probability > location_threshold)


def wilson(values):
    n = len(values)
    if not n:
        return {"N": 0, "value": None, "interval_95": None}
    p = float(np.mean(values))
    z = 1.959963984540054
    mid = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    radius = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    interval_95 = [0. if p == 0. else max(0., mid - radius),
                   1. if p == 1. else min(1., mid + radius)]
    return {"N": n, "value": p, "interval_95": interval_95,
            "successes": int(np.sum(values)), "interval_method": "Wilson"}


def bootstrap_mean(values, rng):
    sample = np.asarray(values)
    n = len(sample)
    means = sample[rng.integers(n, size=(4000, n))].mean(axis=1)
    return {"N": n, "value": float(sample.mean()),
            "interval_95": np.quantile(means, [.025, .975]).tolist(),
            "interval_method": "percentile bootstrap by independent draw, 4000 resamples"}


def sensor_order(fe):
    free_nodes = np.unique(fe.free // 3)
    coords = fe.coords[free_nodes]
    coords = (coords - coords.min(axis=0)) / np.maximum(np.ptp(coords, axis=0), 1e-12)
    best = np.sum((coords - coords.mean(axis=0)) ** 2, axis=1)
    idx = int(best.argmin())
    ordered = []
    min_dist = np.full(len(coords), np.inf)
    for _ in coords:
        ordered.append(idx)
        min_dist = np.minimum(min_dist, np.sum((coords - coords[idx]) ** 2, axis=1))
        min_dist[ordered] = -1
        idx = int(min_dist.argmax())
    return free_nodes[ordered]


def evaluate_draw(mixture, sample_id, member, depth, mechanism, noise_rng, thresholds):
    layout, fe = mixture.layout, mixture.fe
    mean = np.zeros(len(layout.base))
    if member is not None:
        damage = fe.zero.copy()
        damage[member] = depth
        mean = layout.delta(layout.readouts.raw(damage, mechanism, member=member))
    noise = 0. if noise_rng is None else layout.whitening.apply(
        noise_rng.standard_normal(len(mean)) * layout.whitening.sigma)
    posterior = mixture.infer(mean + noise)
    alarm, reject = online_decision(posterior["log_alarm_odds"], posterior["max_member_probability"],
                                    thresholds["alarm_log_odds"], thresholds["location_probability"])
    any_loss = member is not None
    exceeds = depth > DAMAGE_THRESHOLD
    mid = fe.member_ids[member] if any_loss else None
    ci = posterior["members"].get(mid, {}).get("interval_95", (0., 0.))
    ri = posterior["regions"].get(mixture.regions[member], {}).get("interval_95", (0., 0.)) if any_loss else (0., 0.)
    p = posterior["members"].get(mid, {}).get("probability_exceeds_threshold", 0.)
    edge_squares = sum((r["probability_exceeds_threshold"] - (exceeds and j == mid)) ** 2
                       for j, r in posterior["members"].items())
    edge_squares += exceeds and mid not in posterior["members"]
    return {
        "sample_id": sample_id, "truth_member": mid, "truth_depth": depth, "truth_mechanism": mechanism,
        "truth_exceeds_threshold": exceeds, "alarm": alarm, "reject": reject,
        "brier_structure": (posterior["p_exceeds_threshold"] - exceeds) ** 2,
        "brier_edge_mean": edge_squares / fe.n,
        "true_member_interval_cover": ci[0] <= depth <= ci[1] if any_loss else None,
        "true_region_interval_cover": ri[0] <= depth <= ri[1] if any_loss else None,
        **posterior,
    }


def boundary_holdout(mixture, truth_rng, noise_rng, boot, thresholds):
    rows, summary = [], []
    for depth in BOUNDARY_LEVELS:
        band = []
        for mechanism in MECHANISMS:
            for _ in range(BOUNDARY_N_PER_MECHANISM):
                member = int(truth_rng.integers(mixture.fe.n))
                band.append(evaluate_draw(mixture, f"boundary_{len(rows) + len(band):03d}",
                                          member, depth, mechanism, noise_rng, thresholds))
        summary.append({
            "truth_depth": depth, "truth_exceeds_threshold": depth > DAMAGE_THRESHOLD,
            "alarm_rate": wilson([r["alarm"] for r in band]),
            "rejection_rate": wilson([r["reject"] for r in band]),
            "mean_event_probability": bootstrap_mean([r["p_exceeds_threshold"] for r in band], boot),
            "structure_brier": bootstrap_mean([r["brier_structure"] for r in band], boot),
        })
        rows.extend(band)
    return {"summary_by_depth": summary, "draws": rows}


def coverage_diagnostics(rows):
    losses = [r for r in rows if r["truth_member"] is not None]
    kept = [r for r in losses if r["truth_member"] in r["ranked_members"]]
    return {
        "omitted_true_member": wilson([r["truth_member"] not in r["ranked_members"] for r in losses]),
        "true_member_coverage_when_retained": wilson([r["true_member_interval_cover"] for r in kept]),
    }


def holdout(layout, regions, seed):
    mixture = Mixture(layout, regions)
    fe = layout.readouts.fe
    streams = np.random.SeedSequence(seed).spawn(7)
    cal_rng, truth_rng, eval_noise, boot, boundary_truth, boundary_noise, boundary_boot = (
        map(np.random.default_rng, streams))
    cal_scores = []
    for i in range(CAL_N):
        pure_noise = layout.whitening.apply(cal_rng.standard_normal(len(layout.base)) * layout.whitening.sigma)
        result = mixture.infer(pure_noise)
        cal_scores.append({"sample_id": f"cal_{i:03d}", "log_odds": result["log_alarm_odds"],
                           "max_member_probability": result["max_member_probability"]})
    health_limit = upper_order_statistic([r["log_odds"] for r in cal_scores])
    thresholds = {
        "health_log_odds_order_statistic": health_limit,
        "minimum_log_odds": ALARM_MINIMUM_LOG_ODDS,
        "alarm_log_odds": max(health_limit, ALARM_MINIMUM_LOG_ODDS),
        "location_probability": upper_order_statistic([r["max_member_probability"] for r in cal_scores]),
    }
    rows = []
    for i in range(EVAL_N):
        damaged = truth_rng.random() >= .5
        member = int(truth_rng.integers(fe.n)) if damaged else None
        depth = float(truth_rng.uniform(LOWER, UPPER)) if damaged else 0.
        mechanism = MECHANISMS[int(truth_rng.integers(len(MECHANISMS)))] if damaged else None
        rows.append(evaluate_draw(mixture, f"eval_{i:03d}", member, depth, mechanism, eval_noise, thresholds))
    healthy = [r for r in rows if r["truth_member"] is None]
    any_loss = [r for r in rows if r["truth_member"] is not None]
    event_positive = [r for r in any_loss if r["truth_exceeds_threshold"]]
    subthreshold = [r for r in any_loss if not r["truth_exceeds_threshold"]]
    summary = {
        "heldout_false_alarm": wilson([r["alarm"] for r in healthy]),
        "heldout_alarm_subthreshold_loss": wilson([r["alarm"] for r in subthreshold]),
        "heldout_rejection_all": wilson([r["reject"] for r in rows]),
        "heldout_rejection_healthy": wilson([r["reject"] for r in healthy]),
        "heldout_rejection_damaged": wilson([r["reject"] for r in event_positive]),
        "heldout_detection_power": wilson([r["alarm"] for r in event_positive]),
        "structure_brier": bootstrap_mean([r["brier_structure"] for r in rows], boot),
        "edge_brier": bootstrap_mean([r["brier_edge_mean"] for r in rows], boot),
        "true_member_95_interval_coverage": wilson([r["true_member_interval_cover"] for r in any_loss]),
        "true_region_95_interval_coverage": wilson([r["true_region_interval_cover"] for r in any_loss]),
    }
    for k in (3, 5):
        summary[f"effective_top{k}"] = wilson([not r["reject"] and r["truth_member"] in r["ranked_members"][:k]
                                             for r in event_positive])
        summary[f"raw_top{k}"] = wilson([r["truth_member"] in r["ranked_members"][:k] for r in event_positive])
    boundary = boundary_holdout(mixture, boundary_truth, boundary_noise, boundary_boot, thresholds)
    review_fixture = None
    if fe.n == 85:
        review_fixture = evaluate_draw(mixture, "review_gr1_01_59", fe.member_ids.index(59),
                                       .04, AREA, None, thresholds)
    return {
        "seed": seed, "prior": {"p_healthy": .5, "member": "uniform", "mechanism": list(MECHANISMS),
                                "damage_uniform": [LOWER, UPPER], "damage_event": "d > 0.05",
                                "damage_threshold": DAMAGE_THRESHOLD},
        "prior_conditioning": "retain the original prior odds for each included member vs M0; omit other members",
        "candidate_budget": TOP_K, "forward_curve_knots": CURVE_KNOTS.tolist(),
        "thresholds": thresholds, "calibration_scores": cal_scores, "test_metrics": summary, "heldout": rows,
        "holdout_counts": {"healthy": len(healthy), "subthreshold_loss": len(subthreshold),
                           "exceeds_threshold": len(event_positive)},
        "boundary_holdout": boundary, "review_noiseless_fixture": review_fixture,
        "coverage_diagnostics": coverage_diagnostics(rows),
        "curve_count": len(mixture.cache), "evidence_integration_counts": dict(mixture.integrations),
        "calibration_alarm_count": int(sum(r["log_odds"] > thresholds["alarm_log_odds"] for r in cal_scores)),
        "heldout_false_alarm_point_pass": summary["heldout_false_alarm"]["value"] <= .05,
        "heldout_false_alarm_ci_upper_pass": summary["heldout_false_alarm"]["interval_95"][1] <= .05,
    }


def near_collision(fe, regions):
    """Locate an exact scalar-readout collision on gr1_01 with fixed nuisance values."""
    high = .7
    low = .11
    sigma = .01 * max(np.sqrt(np.mean(fe.u0[:, 0] ** 2)), 1e-12)
    leverage, tangent = fe.single_flexibility
    tangent = tangent[:, 0, :]
    best = None
    for dof in np.flatnonzero(fe.free % 3 == 2):
        slope = tangent[dof]
        for a in range(fe.n):
            for b in range(a + 1, fe.n):
                if slope[a] * slope[b] <= 0 or regions[a] == regions[b]:
                    continue
                idx = np.array([a, b])
                magnitudes = abs(slope[idx])
                bottom = np.max(magnitudes * low / (1 - low * leverage[idx]))
                top = np.min(magnitudes * high / (1 - high * leverage[idx]))
                overlap = (top - bottom) / sigma
                if overlap > 8 and .55 < magnitudes[0] / magnitudes[1] < 1.8:
                    observed = np.sign(slope[a]) * (bottom + top) / 2
                    # Select a strong overlapping pair in different known regions.
                    score = (overlap, -abs(np.log(magnitudes[0] / magnitudes[1])))
                    if best is None or score > best[0]:
                        best = (score, dof, idx, observed)
    if best is None:
        raise ValueError("No resolvable but mutually colliding scalar signatures")
    _, dof, idx, observed = best
    exact = np.linspace(LOWER, UPPER, 16001)
    y = np.array([observed / sigma])
    exact_logs, approx_logs, method, matches = [], [], [], []
    for member in idx:
        curve = lambda ds: (tangent[dof, member] * ds / (1 - ds * leverage[member]))[:, None] / sigma
        ref = curve(exact)
        exact_logs.append(discretize(exact, ref @ y - .5 * np.sum(ref ** 2, axis=1))[0])
        # Exact FE curve at the mode and derivatives, with a dense independent FE grid as reference.
        approx = ResponseCurve(CURVE_KNOTS, curve(CURVE_KNOTS)).integrate(y)
        approx_logs.append(approx.log_evidence)
        method.append(approx.integration)
        matches.append(float(observed / (tangent[dof, member] + observed * leverage[member])))

    def weights(evidence):
        logw = np.r_[np.log(.5), np.log(.25) + np.asarray(evidence)]
        return np.exp(logw - logsumexp(logw))

    grid_weights, approximate = weights(exact_logs), weights(approx_logs)
    physical = [fe.single_static(j, d)[dof, 0] - fe.u0[dof, 0] for j, d in zip(idx, matches)]
    return {
        "design": "vertical load, one vertical readout, fixed load and supports, health + two area-loss models",
        "node_id": fe.node_ids[fe.free[dof] // 3], "axis": "Z", "sigma_m": float(sigma),
        "observed_delta_m": float(observed), "members": [fe.member_ids[j] for j in idx],
        "regions": regions[idx].tolist(), "matched_severity": matches,
        "exact_fe_pair_max_difference_m": float(np.ptp(physical)),
        "grid_points_per_member": len(exact), "grid_weights_H0_member1_member2": grid_weights.tolist(),
        "mixture_weights_H0_member1_member2": approximate.tolist(),
        "maximum_weight_error": float(np.max(np.abs(grid_weights - approximate))),
        "component_integrators": method,
    }


def completeness(name, group, fe, regions, readouts):
    order = sensor_order(fe)
    challenges = []
    for case in group.cases[1:]:
        vector = np.array([case.area_losses.get(member, 0.) for member in fe.member_ids])
        for mechanism in MECHANISMS:
            challenges.append((case.id, mechanism, vector, readouts.raw(vector, mechanism)))
    table, tallies = [], []
    for rate, noise, nloads, channel in product(
            (100, 50, 25, 10, 5, 1), (.005, .01, .02), (1, 3), ("static", "modal", "joint")):
        count = floor(len(order) * rate / 100 + .5)
        selected = order[:count]
        row = {"structure": name, "free_node_denominator": len(order), "total_nodes": len(fe.node_ids),
               "nominal_rate_pct": rate, "sensor_count": count, "actual_rate_pct": 100 * count / len(order),
               "measurement_axes": "global_XYZ_free_components",
               "layout": "nested_maximin_normalized_XYZ_center_first", "sensor_node_ids": "|".join(
                   str(fe.node_ids[j]) for j in selected),
               "relative_noise": noise, "static_loads_design": nloads, "observation_channel": channel,
               "static_loads_observed": nloads if channel != "modal" else 0,
               "static_load_ids": ("|".join(load.id for load in group.cases[0].model.loads[:nloads])
                                   if channel != "modal" and count else "n/a"),
               "status": "evaluated" if count else "not_implementable",
               "static_sigma_m_by_load": "n/a", "frequency_sigma_log_hz": "n/a",
               "frequency_sigma_hz_by_mode_linearized": "n/a",
               "shape_sigma_normalized": "n/a", "frequency_count": 0, "mode_shape_count": 0, "active_dofs": 0,
               "n_pilot_replays": 0, "n_detectable": 0, "n_sparse_member": 0, "n_sparse_region": 0,
               "n_sparse_member_same_mechanism": 0, "n_sparse_region_same_mechanism": 0,
               "n_undetectable": 0, "observability_result": "not_implementable",
               "rank_area_loss": "", "rank_modulus_loss": "", "members": fe.n}
        if count:
            layout = readouts.layout(selected, (0, 1, 2), nloads, channel, noise)
            jacs = {kind: layout.jac(kind) for kind in MECHANISMS}
            ranks = {kind: rank_summary(jac)["effective_rank"] for kind, jac in jacs.items()}
            result = []
            for cid, kind, vector, raw in challenges:
                delta = layout.delta(raw)
                local = classify(delta, jacs[kind], vector, regions)
                merged = classify(delta, jacs[kind], vector, regions, competitors=tuple(jacs.values()))
                result.append({
                    **merged, "case_id": cid, "mechanism": kind,
                    "damage_count": int(np.count_nonzero(vector)), "same_mechanism_control": local,
                })
            # For shape-only observable modes, the standard deviation refers to a unit vector.
            row.update({
                "static_sigma_m_by_load": "|".join(f"{s:.10g}" for s in layout.sigma_u) if layout.use_static else "n/a",
                "frequency_sigma_log_hz": noise if layout.use_modes else "n/a",
                "frequency_sigma_hz_by_mode_linearized": "|".join(
                    f"{s:.10g}" for s in noise * np.exp(readouts.baseline[1]) / (2 * np.pi))
                if layout.use_modes else "n/a",
                "shape_sigma_normalized": layout.sigma_shape if layout.use_modes else "n/a",
                "frequency_count": MODES if layout.use_modes else 0,
                "mode_shape_count": int(layout.modal_shape_flags.sum()) if layout.use_modes else 0,
                "active_dofs": len(layout.rows), "n_pilot_replays": len(result),
                "n_detectable": sum(item["detectable"] for item in result),
                "n_sparse_member": sum(item["sparse_member"] for item in result),
                "n_sparse_region": sum(item["sparse_region"] for item in result),
                "n_sparse_member_same_mechanism": sum(item["same_mechanism_control"]["sparse_member"]
                                                     for item in result),
                "n_sparse_region_same_mechanism": sum(item["same_mechanism_control"]["sparse_region"]
                                                     for item in result),
                "n_undetectable": sum(not item["detectable"] for item in result),
                "rank_area_loss": ranks[AREA], "rank_modulus_loss": ranks[MECHANISMS[1]],
            })
            row["observability_result"] = ("includes_member_localization" if row["n_sparse_member"] else
                                           "includes_region_localization" if row["n_sparse_region"] else
                                           "detection_only" if row["n_detectable"] else "unidentifiable")
            tallies.append({"condition": [rate, noise, nloads, channel], "nuisance_rank": len(layout.whitening.q.T),
                            "pilot_observability": result})
        table.append(row)
    return table, tallies


def verify_pilot_archive(name, group, fe):
    checks = []
    for case in group.cases:
        folder = PILOT / name / case.id
        vector = np.array([case.area_losses.get(member, 0.) for member in fe.member_ids])
        frequency = np.loadtxt(folder / "frequencies.txt")[:MODES, 1]
        calculated = np.sqrt(fe.modes(vector, shapes=False)[0]) / (2 * np.pi)
        static = []
        for index in range(len(case.model.loads)):
            archive = np.loadtxt(folder / f"u{index + 1:02d}.txt")
            by_node = {int(row[0]): row[1:] for row in archive}
            static.append(np.stack([by_node[node] for node in fe.node_ids]).ravel()[fe.free])
        static = np.stack(static, axis=1)
        difference = np.linalg.norm(fe.static(vector) - static, axis=0) / np.linalg.norm(static, axis=0)
        checks.append({"case_id": case.id, "u_relative_l2_by_load": difference.tolist(),
                       "frequency_max_relative": float(np.max(abs(calculated / frequency - 1)))})
    return checks


def mechanism_review_fixture(fe, regions, readouts):
    layout = readouts.layout(sensor_order(fe)[:4], (0, 1, 2), 1, "modal", .02)
    jacs = {kind: layout.jac(kind) for kind in MECHANISMS}
    truth_kind = MECHANISMS[1]
    rod = fe.member_ids.index(53)
    damage = fe.zero.copy()
    damage[rod] = .15
    signal = jacs[truth_kind][:, rod] * .15
    delta = layout.delta(readouts.raw(damage, truth_kind))
    nearest = {}
    for kind, jac in jacs.items():
        sq = np.einsum("ij,ij->j", jac, jac)
        distances = replacement_distances(jac, signal, sq, UPPER)
        distances[rod] = np.inf
        j = int(np.argmin(distances))
        nearest[kind] = {"member_id": fe.member_ids[j], "distance": float(distances[j])}
    return {
        "truth_member": 53, "truth_depth": .15, "truth_mechanism": truth_kind,
        "sensor_count": 4, "relative_noise": .02, "observation_channel": "modal",
        "nearest_by_competitor_mechanism": nearest,
        "same_mechanism": classify(delta, jacs[truth_kind], damage, regions),
        "unknown_mechanism": classify(delta, jacs[truth_kind], damage, regions,
                                      competitors=tuple(jacs.values())),
    }


def run_3d():
    result, all_rows = {}, []
    for i, (name, group, fe, regions, readouts) in enumerate(spatial_inputs()):
        order = sensor_order(fe)
        subset = order[:floor(len(order) / 2 + .5)]
        layout = readouts.layout(subset, (0, 1, 2), 3, "joint", .01)
        probability = holdout(layout, regions, [SEED, 31, i])
        table, descriptions = completeness(name, group, fe, regions, readouts)
        all_rows.extend(table)
        result[name] = {
            "geometry": group.geometry, "members": fe.n, "free_dofs": len(fe.free),
            "healthy_pilot_id": group.cases[0].id, "free_nodes": len(order),
            "holdout_design": {"nodes": [fe.node_ids[j] for j in subset], "axes": "XYZ free components",
                               "loads": [load.id for load in group.cases[0].model.loads],
                               "sigma_static_m": layout.sigma_u.tolist(), "sigma_log_hz": .01,
                               "sigma_mode_shape": layout.sigma_shape, "modes": MODES,
                               "frequency_reference_hz": (np.sqrt(fe.healthy_modes[0][:MODES]) / (2 * np.pi)).tolist()},
            **probability, "completeness_observability": descriptions,
            "pilot_archive_checks": verify_pilot_archive(name, group, fe),
        }
        if name == "gr1_01":
            result[name]["near_collision"] = near_collision(fe, regions)
        if name == "airport_roof":
            result[name]["mechanism_review_fixture"] = mechanism_review_fixture(fe, regions, readouts)
    return result, all_rows
