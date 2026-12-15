"""Estimate X/Z instrument response and noise of fixed-layout healthy differences."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np


AXES = ("X", "Z")
READINGS = 18


def matrix(values, columns, name, minimum=1):
    result = np.asarray(values, dtype=float)
    if (result.ndim != 2 or result.shape[1] != columns or len(result) < minimum
            or not np.isfinite(result).all()):
        raise ValueError(f"{name} needs at least {minimum} finite rows of {columns} values")
    return result


def fit_axis(entry):
    samples = entry["samples"]
    reference = matrix([row["reference_m"] for row in samples], 2, "axis reference", 5)
    reading = matrix([row["reading_m"] for row in samples], 2, "axis reading", 5)
    time = matrix([[row["time_s"]] for row in samples], 1, "acquisition time", 5)
    predictors = np.column_stack((reference, time))
    center = predictors.mean(axis=0)
    scale = predictors.std(axis=0)
    if (scale == 0).any():
        raise ValueError(f"{entry['node']}: vary both reference axes and acquisition time")
    design = np.column_stack((np.ones(len(samples)), (predictors - center) / scale))
    coefficients, _, rank, singular_values = np.linalg.lstsq(design, reading, rcond=None)
    if rank < design.shape[1]:
        raise ValueError(f"{entry['node']}: reference motion and drift cannot be separated")
    slope = coefficients[1:] / scale[:, None]
    residual = reading - design @ coefficients
    branches = {}
    zero = []
    for row, error in zip(samples, residual):
        branch = row["branch"]
        if branch == "zero":
            zero.append(error)
        elif branch in ("forward", "reverse"):
            branches.setdefault(row["step_id"], {}).setdefault(branch, []).append(error)
        else:
            raise ValueError(f"Invalid motion branch {branch}")
    reversals = {step: (np.mean(rows["forward"], axis=0) - np.mean(rows["reverse"], axis=0)).tolist()
                 for step, rows in branches.items() if len(rows) == 2}
    gain = slope[:2].T
    return {
        "node": entry["node"], "reference_id": entry["reference_id"], "sample_count": len(samples),
        "reference_span_m": np.ptp(reference, axis=0).tolist(), "center_time_s": float(center[2]),
        "design_condition_number": float(singular_values[0] / singular_values[-1]),
        "offset_at_center_time_zero_reference_m": (coefficients[0] - center[:2] @ slope[:2]).tolist(),
        "gain_reading_by_reference_axis": gain.tolist(), "time_drift_m_per_s": slope[2].tolist(),
        "residual_sd_m": np.sqrt((residual ** 2).sum(axis=0) / (len(samples) - rank)).tolist(),
        "zero_residual_sd_m": np.std(zero, axis=0, ddof=1).tolist() if len(zero) >= 2 else None,
        "zero_count": len(zero), "reversal_residual_difference_m": reversals,
    }


def differences(blocks):
    if len(blocks) < 2 or len({row["id"] for row in blocks}) != len(blocks):
        raise ValueError("At least two uniquely identified reference blocks are required per split")
    vectors = []
    for block in blocks:
        reference = matrix([block["reference_m"]], READINGS, "healthy reference")[0]
        current = matrix(block["current_m"], READINGS, "healthy current", 2)
        vectors.append(current - reference)
    return vectors


def split_covariance(vectors):
    means = np.array([rows.mean(axis=0) for rows in vectors])
    centered = [rows - mean for rows, mean in zip(vectors, means)]
    sizes = np.array([len(rows) for rows in vectors])
    within = sum(rows.T @ rows for rows in centered) / np.sum(sizes - 1)
    shared = np.cov(means, rowvar=False, ddof=1) - within * np.mean(1 / sizes)
    return means.mean(axis=0), within, shared


def shrink(covariance, fraction):
    return (1 - fraction) * covariance + fraction * np.diag(np.diag(covariance))


def layout_covariance(layout, fraction):
    channels = layout["channels"]
    channel_keys = {(row["node"], row["axis"], row["load"]) for row in channels}
    if (len(channels) != READINGS or len(channel_keys) != READINGS
            or any(row["axis"] not in AXES for row in channels)):
        raise ValueError("Provide 18 unique ordered channels with X or Z axes")
    fit_blocks = layout["fit_blocks"]
    validation_blocks = layout["validation_blocks"]
    if {row["id"] for row in fit_blocks} & {row["id"] for row in validation_blocks}:
        raise ValueError("Fit and validation blocks must use disjoint reference IDs")
    fit = differences(fit_blocks)
    validation = differences(validation_blocks)
    center, within, raw_shared = split_covariance(fit)
    eigenvalues, eigenvectors = np.linalg.eigh(raw_shared)
    shared = (eigenvectors * eigenvalues.clip(min=0)) @ eigenvectors.T
    working_within = shrink(within, fraction)
    working_shared = shrink(shared, fraction)
    combined = working_within + working_shared
    try:
        lower = np.linalg.cholesky(combined)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{layout['id']}: differential covariance has an unresolved zero-variance direction") from error
    valid_center, valid_within, valid_shared = split_covariance(validation)
    whitening = np.linalg.solve(lower, np.eye(READINGS))
    validation_covariance = whitening @ (valid_within + valid_shared) @ whitening.T
    return {
        "id": layout["id"], "condition": layout["condition"], "channels": channels,
        "fit_block_count": len(fit), "validation_block_count": len(validation),
        "fit_current_count": sum(map(len, fit)), "validation_current_count": sum(map(len, validation)),
        "healthy_difference_center_m": center.tolist(), "within_sd_m": np.sqrt(np.diag(within)).tolist(),
        "differential_sd_m": np.sqrt(np.diag(combined)).tolist(),
        "raw_within_covariance_m2": within.tolist(), "raw_shared_covariance_m2": raw_shared.tolist(),
        "raw_shared_negative_eigenvalues_m2": eigenvalues[eigenvalues < 0].tolist(),
        "working_within_covariance_m2": working_within.tolist(), "working_shared_covariance_m2": working_shared.tolist(),
        "working_difference_covariance_m2": combined.tolist(), "difference_cholesky_m": lower.tolist(),
        "validation_center_m": valid_center.tolist(),
        "validation_whitened_center": (whitening @ (valid_center - center)).tolist(),
        "validation_whitened_covariance_raw": validation_covariance.tolist(),
        "validation_whitened_variance_range": [float(np.diag(validation_covariance).min()),
                                               float(np.diag(validation_covariance).max())],
    }


def direction_ratios(layouts):
    results = []
    for first, second in combinations(layouts, 2):
        if first["condition"] != second["condition"]:
            continue
        for horizontal, vertical in ((first, second), (second, first)):
            vertical_channels = {(row["node"], row["load"]): j for j, row in enumerate(vertical["channels"])
                                 if row["axis"] == "Z"}
            for i, row in enumerate(horizontal["channels"]):
                key = (row["node"], row["load"])
                if row["axis"] != "X" or key not in vertical_channels:
                    continue
                j = vertical_channels[key]
                within_z = vertical["within_sd_m"][j]
                results.append({"condition": first["condition"], "node": row["node"], "load": row["load"],
                                "x_layout": horizontal["id"], "z_layout": vertical["id"],
                                "within_sd_x_over_z": horizontal["within_sd_m"][i] / within_z if within_z else None,
                                "differential_sd_x_over_z": horizontal["differential_sd_m"][i] / vertical["differential_sd_m"][j]})
    return results


def calibrate(payload, fraction):
    axis = [fit_axis(entry) for entry in payload["axis_calibrations"]]
    layouts = [layout_covariance(layout, fraction) for layout in payload["observations"]]
    return {"source": payload["source"], "axis_order": list(AXES), "diagonal_shrinkage": fraction,
            "axis_calibrations": axis, "observations": layouts, "same_node_load_direction_ratios": direction_ratios(layouts)}


def demo(fraction):
    rng = np.random.default_rng(20261128)
    gain = np.array([[1.02, .035], [-.021, .986]])
    drift = np.array([.16, -.10]) * 1e-9
    times = rng.permutation(321)
    reference = rng.integers(-4, 5, size=(len(times), 2)) * .25e-6
    reference[:21] = 0
    reading = reference @ gain.T + times[:, None] * drift + rng.normal(0, 3e-9, reference.shape)
    samples = [{"time_s": int(time), "reference_m": position.tolist(), "reading_m": measured.tolist(),
                "step_id": str(tuple(position.tolist())), "branch": "zero" if i < 21 else ("forward", "reverse")[i % 2]}
               for i, (time, position, measured) in enumerate(zip(times, reference, reading))]
    layouts = []
    expected = []
    for name, horizontal in (("all_z", False), ("one_x", True)):
        channels = [{"node": f"N{node}", "axis": "X" if horizontal and node == 1 else "Z", "load": f"L{load}"}
                    for node in range(1, 7) for load in range(1, 4)]
        sd = np.array([(.10 if row["axis"] == "Z" else .05) * 1e-6 for row in channels])
        within = np.diag(sd ** 2 * .85) + .15 * np.outer(sd, sd)
        shared = np.diag(sd ** 2 * .22) + .30 * np.outer(sd, sd)
        blocks = []
        baseline = np.linspace(-5e-6, 3e-6, READINGS)
        for i in range(800):
            reference = baseline + rng.multivariate_normal(np.zeros(READINGS), shared)
            current = baseline + rng.multivariate_normal(np.zeros(READINGS), within, size=8)
            blocks.append({"id": f"{name}-{i}", "reference_m": reference.tolist(), "current_m": current.tolist()})
        layouts.append({"id": name, "condition": "synthetic_healthy", "channels": channels,
                        "fit_blocks": blocks[:600], "validation_blocks": blocks[600:]})
        expected.append((within, shared))
    payload = {"source": "synthetic_software_check", "axis_calibrations": [{"node": "N1", "reference_id": "synthetic", "samples": samples}],
               "observations": layouts}
    result = calibrate(payload, fraction)
    if not np.allclose(result["axis_calibrations"][0]["gain_reading_by_reference_axis"], gain, atol=.002, rtol=0):
        raise RuntimeError("Synthetic X/Z response recovery failed")
    if not np.allclose(result["axis_calibrations"][0]["time_drift_m_per_s"], drift, atol=.01e-9, rtol=0):
        raise RuntimeError("Synthetic time drift recovery failed")
    errors = {}
    for estimate, (within, shared) in zip(result["observations"], expected):
        within_error = np.linalg.norm(estimate["raw_within_covariance_m2"] - within) / np.linalg.norm(within)
        shared_error = np.linalg.norm(estimate["raw_shared_covariance_m2"] - shared) / np.linalg.norm(shared)
        lower = np.array(estimate["difference_cholesky_m"])
        if (within_error > .09 or shared_error > .15
                or not np.allclose(lower @ lower.T, estimate["working_difference_covariance_m2"], rtol=1e-10, atol=1e-25)):
            raise RuntimeError("Synthetic differential covariance recovery failed")
        errors[estimate["id"]] = {"relative_within_covariance_error": float(within_error),
                                  "relative_shared_covariance_error": float(shared_error)}
    result["synthetic_check"] = {"injected_gain": gain.tolist(), "injected_drift_m_per_s": drift.tolist(),
                                 "injected_within_sd_x_over_z": .5, "relative_frobenius_errors": errors}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--demo", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shrinkage", type=float, default=.05, help="fraction of the working covariance shrunk to its diagonal")
    args = parser.parse_args()
    if not 0 <= args.shrinkage <= 1:
        parser.error("shrinkage must be between 0 and 1")
    if args.input and args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    result = (demo(args.shrinkage) if args.demo
              else calibrate(json.loads(args.input.read_text(encoding="utf-8-sig")), args.shrinkage))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved calibration of {len(result['axis_calibrations'])} nodes and {len(result['observations'])} layouts")


if __name__ == "__main__":
    main()
