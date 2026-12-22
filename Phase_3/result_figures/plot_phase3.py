"""Plot Phase 3 development results from a compact, reproducible CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
SUMMARY = "figure_data.csv"
LEVELS = (1, 5, 10, 25, 50, 100)
FAMILIES = ("F1", "C1", "C2")
COLUMNS = ("figure", "group", "parents", "events", "trials", "low", "high")
INK, MUTED, BLUE, ORANGE, GRAY = "#1c2b39", "#495969", "#21618a", "#aa462b", "#6d7e90"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find_row(rows, **keys):
    matches = [row for row in rows if all(row[key] == value for key, value in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {keys}, found {len(matches)}")
    return matches[0]


def extract(stage, target):
    a = read_csv(stage / "T04-A" / "results.csv")
    b = read_csv(stage / "T04-B" / "results.csv")
    cases = [r for r in read_csv(stage / "T04-B" / "cases.csv")
             if r["condition"] == "geo10" and r["scope"] == "healthy"]
    points = []
    for level in LEVELS:
        row = find_row(a, condition=f"geo{level:02d}", method="A0", scope="primary", axis="all", level="all")
        points.append(dict(
            figure="coverage", group=level, parents=row["n_graph"], events=row["top_hit"], trials=row["n"],
            low=row["top_hit_rate_lo"], high=row["top_hit_rate_hi"],
        ))
    for family in FAMILIES:
        records = [r for r in cases if r["family"] == family]
        points.append(dict(figure="false_alarm", group=family, parents=len({r["g"] for r in records}),
                           events=sum(int(r["alarm"]) for r in records), trials=len(records)))
    pooled = find_row(b, condition="geo10", scope="healthy", axis="all", level="all", policy="frozen")
    if len(cases) != int(pooled["n"]) or sum(int(r["alarm"]) for r in cases) != int(pooled["false_alarm"]):
        raise ValueError("T04-B case totals differ from the pooled table")
    points.append(dict(figure="false_alarm", group="all", parents=pooled["graphs"],
                       events=pooled["false_alarm"], trials=pooled["n"],
                       low=pooled["alarm_rate_lo"], high=pooled["alarm_rate_hi"]))
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)


def rate(row):
    k, n = int(row["events"]), int(row["trials"])
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"Invalid event count for {row['group']}")
    return 100 * k / n


def interval(row):
    value = rate(row)
    low, high = float(row["low"]) * 100, float(row["high"]) * 100
    if not 0 <= low <= value <= high <= 100:
        raise ValueError(f"Invalid interval for {row['group']}")
    return [[value - low], [high - value]]


def canvas(title, subtitle, left=0.15):
    fig, ax = plt.subplots(figsize=(7.2, 3.65))
    fig.subplots_adjust(left=left, right=0.95, bottom=0.22, top=0.76)
    fig.text(0.04, 0.92, title, fontweight="bold", fontsize=16, color=INK, va="top")
    fig.text(0.04, 0.82, subtitle, fontsize=9, color=MUTED, va="top")
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color=GRAY, pad=6)
    return fig, ax


def export(fig, out, name, note, svg):
    fig.text(0.04, 0.045, note, fontsize=8, color=MUTED, va="bottom")
    fig.savefig(out / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(out / f"{name}.pdf", facecolor="white", metadata={"CreationDate": None})
    if svg:
        fig.savefig(out / f"{name}.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)


def coverage_plot(data, out, svg):
    rows = [find_row(data, figure="coverage", group=str(level)) for level in LEVELS]
    if {(r["parents"], r["trials"]) for r in rows} != {("30", "360")}:
        raise ValueError("The coverage comparison must use the same 30 parents and 360 cases")
    x = range(len(rows))
    values = [rate(row) for row in rows]
    fig, ax = canvas("More sensors improve development coverage",
                     "T04-A  |  A0, geometric layout, 30 development parents")
    ax.plot(x, values, color=BLUE, linewidth=2, marker="o", markersize=5)
    for j, row in enumerate(rows):
        ax.errorbar(j, values[j], yerr=interval(row), fmt="none", color=BLUE, capsize=4)
    ax.set_xticks(x, [f"{level}%" for level in LEVELS])
    ax.set(xlim=(-0.3, 5.65), ylim=(-0.7, 17), xlabel="Nominal share of vertical displacement sensors",
           ylabel="Effective top-3 (%)")
    ax.set_yticks((0, 4, 8, 12, 16))
    ax.grid(axis="y", color="#dce4ea", linewidth=0.7)
    ax.annotate(f"{rows[-1]['events']}/{rows[-1]['trials']}", (5, values[-1]),
                xytext=(12, 0), textcoords="offset points", ha="left", va="center", color=INK)
    export(fig, out, "sensor_coverage",
           "10% and 25% stiffness loss, equally weighted. Whiskers show 95% parent-bootstrap intervals.", svg)


def alarm_plot(data, out, svg):
    rows = [find_row(data, figure="false_alarm", group=family) for family in (*FAMILIES, "all")]
    counts = [(int(r["events"]), int(r["trials"])) for r in rows]
    if tuple(map(sum, zip(*counts[:-1]))) != counts[-1]:
        raise ValueError("Family counts must agree with the pooled results")
    fig, ax = canvas("Healthy false alarms by structure family",
                     "T04-B  |  Held-out folds within the same 30 development parents", left=0.29)
    ax.axvline(5, linestyle="--", linewidth=1.1, color=GRAY)
    ax.text(5.13, -0.56, "5% target", fontsize=8, color=MUTED, va="bottom")
    for j, (row, color) in enumerate(zip(rows, (BLUE, ORANGE, BLUE, GRAY))):
        value = rate(row)
        ax.barh(j, value, height=0.42, color=color)
        right = value
        if row["high"]:
            ax.errorbar(value, j, xerr=interval(row), fmt="none", color=INK, capsize=4)
            right = float(row["high"]) * 100
        ax.text(right + 0.26, j, f"{value:.2f}%", va="center", color=INK, fontsize=9)
    labels = ["F1  Flat grid", "C1  Cylindrical grid", "C2  Spherical grid", "All families"]
    ax.set_yticks(range(4), [f"{label}\n{k}/{n}" for label, (k, n) in zip(labels, counts)])
    ax.set(xlim=(0, 13), ylim=(3.5, -0.84), xlabel="False-alarm rate (%)")
    ax.set_xticks((0, 2.5, 5, 7.5, 10, 12.5), ("0", "2.5", "5", "7.5", "10", "12.5"))
    export(fig, out, "false_alarm_by_family",
           "Pooled 95% parent-bootstrap interval: 2.50%-7.22%. Family bars show point estimates.", svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, help="Re-extract summary from an archived Phase_3/stage_1")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--svg", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = HERE / SUMMARY
    if args.stage:
        source = args.output_dir / SUMMARY
        extract(args.stage, source)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "inverse-truss-phase3",
    })
    data = read_csv(source)
    coverage_plot(data, args.output_dir, args.svg)
    alarm_plot(data, args.output_dir, args.svg)


if __name__ == "__main__":
    main()
