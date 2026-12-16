"""Render Phase 2 result figures from the published aggregate CSV."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
DATA_FILE = "figure_data.csv"
SCALE_KEYS = ("S1", "S2", "S3", "S4", "S5")
SCENARIO_KEYS = ("A", "C_new", "D")
PENALTY_KEYS = ("1aP_130", "1bP_130")
TIMING_KEYS = ("Classic", "Arm2")
FIELDS = (
    "figure", "group", "estimate", "lower_95", "upper_95",
    "parents", "graph_loads", "executions", "requests", "rhs",
)
BLUE = "#21618a"
ORANGE = "#aa462b"
TEAL = "#14776c"
GRAY = "#6d7e90"
INK = "#1c2b39"
MUTED = "#495969"
GRID = "#dce4ea"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def unique_row(rows, **keys):
    matches = [row for row in rows if all(row[key] == value for key, value in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {keys}, found {len(matches)}")
    return matches[0]


def percent(value):
    return f"{100 * float(value):.12g}" if value else ""


def extract_summary(tables, target):
    errors = read_csv(tables / "ABCD.csv")
    paired = read_csv(tables / "paired.csv")
    timing = read_csv(tables / "cost_totals.csv")
    rows = []

    def append_error(figure, key, panel, subset):
        row = unique_row(errors, panel=panel, subset=subset, method="0aP_130")
        if int(row["failed"]):
            raise ValueError(f"Unexpected failures for {panel}/{subset}")
        rows.append(dict(
            figure=figure, group=key, estimate=percent(row["E"]),
            lower_95=percent(row["lo"]), upper_95=percent(row["hi"]),
            parents=row["parents"], graph_loads=row["loads"], executions=row["executions"],
        ))

    for scale in SCALE_KEYS:
        append_error("scale", scale, "A", scale)
    for scenario in SCENARIO_KEYS:
        append_error("scenario", scenario, scenario, "all")

    baseline = unique_row(errors, panel="A", subset="all", method="0bP_130")
    for method in PENALTY_KEYS:
        row = unique_row(paired, panel="A", subset="all", left="0bP_130", right=method, seed="mean")
        if row["n"] != baseline["parents"]:
            raise ValueError(f"Different paired parent count for {method}")
        rows.append(dict(
            figure="penalty", group=method, estimate=percent(row["value"]),
            lower_95=percent(row["lo"]), upper_95=percent(row["hi"]),
            parents=row["n"], graph_loads=baseline["loads"], executions=baseline["executions"],
        ))

    for method in TIMING_KEYS:
        row = unique_row(timing, method=method)
        if int(row["failed"]):
            raise ValueError(f"Unexpected timing failures for {method}")
        rows.append(dict(
            figure="timing", group=method, estimate=row["sum_forward_s"],
            requests=row["reps"], rhs=row["rhs"],
        ))

    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def figure_rows(data, figure, keys):
    selections = [unique_row(data, figure=figure, group=key) for key in keys]
    for record in selections:
        estimate = float(record["estimate"])
        low, high = record["lower_95"], record["upper_95"]
        if not math.isfinite(estimate) or bool(low) != bool(high):
            raise ValueError(f"Invalid estimate or bounds for {record['group']}")
        if low and not float(low) <= estimate <= float(high):
            raise ValueError(f"Estimate lies outside its bounds for {record['group']}")
    return selections


def uncertainty(row):
    value = float(row["estimate"])
    return [[value - float(row["lower_95"])], [float(row["upper_95"]) - value]]


def canvas(title, subtitle, left=0.14, bottom=0.22):
    fig, ax = plt.subplots(figsize=(7.2, 3.65))
    fig.subplots_adjust(left=left, right=0.95, bottom=bottom, top=0.76)
    fig.text(0.04, 0.92, title, color=INK, fontsize=16, weight="bold", va="top")
    fig.text(0.04, 0.82, subtitle, color=MUTED, fontsize=9, va="top")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    return fig, ax


def note(fig, text):
    fig.text(0.04, 0.045, text, color=MUTED, fontsize=8, va="bottom")


def export(fig, out, name, svg):
    fig.savefig(out / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(out / f"{name}.pdf", facecolor="white", metadata={"CreationDate": None})
    if svg:
        fig.savefig(out / f"{name}.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)


def scale_plot(data, out, svg):
    rows = figure_rows(data, "scale", SCALE_KEYS)
    x = list(range(len(rows)))
    values = [float(row["estimate"]) for row in rows]
    fig, ax = canvas("Forward error across structure scales", "0a-P model  |  Unseen geometry and template loads")
    ax.axvspan(2.5, 4.4, color="#eaf1f6", linewidth=0)
    ax.text(3.46, 32, "Beyond training scales", color=BLUE, fontsize=9, ha="center")
    ax.plot(x, values, color=BLUE, marker="o", markersize=4.7, linewidth=2.2)
    for position, value, row in zip(x, values, rows):
        ax.errorbar(position, value, yerr=uncertainty(row), fmt="none", ecolor=BLUE,
                    elinewidth=1.3, capsize=3)
    ax.set_xticks(x, [f"{row['group']}\n{row['parents']} parents" for row in rows])
    ax.set(xlim=(-0.3, 4.4), ylim=(0, 36), ylabel="Relative error E (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    note(fig, "Displacement, axial force and reaction weighted equally. Whiskers show 95% bootstrap intervals.")
    export(fig, out, "scale_error", svg)


def scenario_plot(data, out, svg):
    rows = figure_rows(data, "scenario", SCENARIO_KEYS)
    labels = (
        "A  Unseen geometry, template loads",
        "C  Known geometry, new load",
        "D  Unseen geometry, new load",
    )
    fig, ax = canvas("Forward error by loading scenario", "0a-P, same frozen weights across evaluation scenarios", left=0.43)
    for y, row, color in zip(range(3), rows, (BLUE, ORANGE, ORANGE)):
        value = float(row["estimate"])
        ax.barh(y, value, color=color, height=0.49)
        x_label = value
        if row["upper_95"]:
            ax.errorbar(value, y, xerr=uncertainty(row), fmt="none", ecolor=INK, capsize=4)
            x_label = float(row["upper_95"])
        ax.text(x_label + 3, y, f"{value:.2f}%", color=INK, va="center", fontsize=9)
    ax.set_yticks(range(3), [f"{label}\nn = {row['parents']}" for label, row in zip(labels, rows)])
    ax.invert_yaxis()
    ax.set(xlim=(0, 143), xlabel="Relative error E (%)")
    ax.tick_params(axis="x", length=3, color=GRAY)
    note(fig, "One new point load per geometry in C and D. The 95% intervals are available for A and D.")
    export(fig, out, "load_generalization", svg)


def penalty_plot(data, out, svg):
    rows = figure_rows(data, "penalty", PENALTY_KEYS)
    fig, ax = canvas("Effect of physics penalties on forward error", "Relative to 0b-P without a penalty  |  Template loads on 40 unseen geometries", left=0.34)
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1.2)
    for y, row, color in zip(range(2), rows, (ORANGE, TEAL)):
        value = float(row["estimate"])
        ax.errorbar(value, y, xerr=uncertainty(row), fmt="o", color=color,
                    linewidth=1.6, capsize=4, markersize=7)
        right = value >= 0
        anchor = float(row["upper_95"]) + 0.85 if right else float(row["lower_95"]) - 0.85
        ax.text(anchor, y, f"{value:+.2f}", color=INK, va="center",
                ha="left" if right else "right", fontsize=9)
    ax.set_yticks(range(2), ["1a-P  Equilibrium residual", "1b-P  Potential energy"])
    ax.set(xlim=(-10, 26), ylim=(1.55, -0.55), xlabel="Change in error E (percentage points)")
    ax.tick_params(axis="x", length=3, color=GRAY)
    note(fig, "Negative values indicate lower error. Intervals are 95% paired, parent-level bootstrap intervals.")
    export(fig, out, "physics_penalties", svg)


def timing_plot(data, out, svg):
    rows = figure_rows(data, "timing", TIMING_KEYS)
    classic, warm = [float(row["estimate"]) for row in rows]
    requests, rhs = rows[0]["requests"], rows[0]["rhs"]
    if (requests, rhs) != (rows[1]["requests"], rows[1]["rhs"]):
        raise ValueError("PCG timings must have the same workload")
    fig, ax = canvas(
        "PCG forward time at matched tolerance",
        f"CPU, relative tolerance 1e-6  |  {requests} requests and {int(rhs):,} right-hand sides per method",
        left=0.27,
    )
    ax.barh((0, 1), (classic, warm), height=0.46, color=(GRAY, ORANGE))
    for y, elapsed in enumerate((classic, warm)):
        ax.text(elapsed - 3, y, f"{elapsed:.2f} s", color="white", va="center", ha="right", fontsize=10)
    ax.set_yticks((0, 1), ["Classic-PCG\nZero initial guess", "Arm-2\nNeural warm start"])
    ax.set(xlim=(0, 105), ylim=(1.6, -0.6), xlabel="Cumulative forward time (s)")
    ax.tick_params(axis="x", length=3, color=GRAY)
    note(fig, "Measured development workload. Timing totals include initialization and response recovery.")
    export(fig, out, "pcg_timing", svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, help="Rebuild the small summary from archived 04 result tables")
    parser.add_argument("--output-dir", type=Path, default=HERE, help="Destination for PNG and PDF files")
    parser.add_argument("--svg", action="store_true", help="Also export editable SVG files")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = HERE / DATA_FILE
    if args.tables:
        source = args.output_dir / DATA_FILE
        extract_summary(args.tables, source)

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "inverse-truss-phase2",
    })
    data = read_csv(source)
    for plot in (scale_plot, scenario_plot, penalty_plot, timing_plot):
        plot(data, args.output_dir, args.svg)


if __name__ == "__main__":
    main()
