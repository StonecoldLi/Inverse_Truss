"""Render development figures from the small published tables and G106 model."""
import argparse
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from math import comb, sin, cos, radians
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1] / "Phase_2/第3章_局部荷载与损伤增量_20261228/inputs/examples"
INK, MUTED, LINE = "#17324B", "#445E72", "#CFDAE2"
BLUE, TEAL, RUST = "#215C94", "#007E72", "#BD5228"
FORMS = ("single", "double", "triple")
SCENARIOS = ("clean", "force", "temp", "support", "all", "drift")
STYLES = {"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
          "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9.1,
          "svg.fonttype": "none", "svg.hashsalt": "truss-studies",
          "axes.spines.right": False, "axes.spines.top": False, "axes.labelpad": 6,
          "axes.edgecolor": "#8397A6", "axes.labelcolor": INK, "xtick.color": INK,
          "ytick.color": INK, "text.color": INK, "legend.frameon": False}


def indexed(name, *keys):
    with (HERE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    result = {tuple(r[k] for k in keys): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate keys in {name}")
    return result


def base(title, sub, height=3.98):
    fig, ax = plt.subplots(figsize=(7.2, height))
    fig.text(.045, .937, title, fontsize=14, weight="bold", va="top")
    fig.text(.045, .844, sub, fontsize=9.1, va="top", color=MUTED)
    ax.tick_params(length=3, pad=5, color=MUTED)
    return fig, ax


def finish(fig, name, note, args):
    fig.text(.045, .042, note, va="bottom", fontsize=8.3, color=MUTED)
    out = args.out / name
    fig.savefig(out.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None})
    if args.svg:
        fig.savefig(out.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)


def layout(args):
    model = json.loads((EXAMPLES / "G106_2.json").read_bytes())
    request = json.loads((EXAMPLES / "G106_request.json").read_bytes())
    case, = request["queries"]
    changes = dict(case["changes"])
    a, b = radians(18), radians(32)
    # Orthographic projection, with vertical forces left vertical.
    pos = {i: (x*cos(a) - y*sin(a), (x*sin(a) + y*cos(a))*sin(b) + z*cos(b))
           for i, x, y, z, *_ in model["nodes"]}
    if not set(changes) <= {e[0] for e in model["bars"]}:
        raise ValueError("A modified member is absent from the model")
    fig, ax = base("Four stiffness changes under a pair of forces",
                   f"G106   /   {len(pos)} nodes   ·   {len(model['bars'])} members   ·   8 vertical displacement readings", 3.52)
    fig.subplots_adjust(left=.045, right=.955, bottom=.185, top=.785)
    ax.set_aspect("equal")
    ax.set(xlim=(-1.8, 30.55), ylim=(-1.2, 9.05))
    ax.axis("off")
    for i, start, end, *rest in model["bars"]:
        marked = i in changes
        ax.plot(*zip(pos[start], pos[end]), color=RUST if marked else "#8299AC",
                lw=2.5 if marked else .68, zorder=4 if marked else 1, solid_capstyle="round")
    ax.scatter(*zip(*pos.values()), s=6, color=INK, zorder=3)
    ax.scatter(*zip(*(pos[i] for i, axis in request["observations"] if axis == "Z")),
               s=25, facecolor=TEAL, edgecolor="white", lw=.7, zorder=5)
    for i, fx, fy, fz in case["points"]:
        if fx or fy:
            raise ValueError("Expected vertical point loads")
        x, y = pos[i]
        upper, lower = y + 1.65, y + .14
        tail, head = (lower, upper) if fz > 0 else (upper, lower)
        ax.annotate("", (x, head), (x, tail),
                    arrowprops=dict(arrowstyle="-|>", lw=1.5, color=BLUE, shrinkA=0, shrinkB=0))
        ax.text(x + (0.45 if fz < 0 else -0.45), y + 1.24, f"{fz:+g} N",
                color=BLUE, weight="bold", ha="left" if fz < 0 else "right", va="center")
    handles = [Line2D([], [], color="#8299AC", label="Original geometry"),
               Line2D([], [], color=RUST, lw=2.6, label="Reduced stiffness"),
               Line2D([], [], color=TEAL, ls="", marker="o", ms=5, label="Observation node")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .156), ncol=3, fontsize=8.8)
    desc = "    ".join(f"#{i}   {100*d:.2f}%" for i, d in sorted(changes.items()))
    finish(fig, "g106_layout", "Prescribed loss of axial stiffness     " + desc, args)


def bars(fig, ax, categories, series, ylabel):
    fig.subplots_adjust(left=.114, right=.967, bottom=.184, top=.658)
    for (name, values), color, offset in zip(series, (BLUE, TEAL, RUST), (-.258, 0, .258)):
        x = [i + offset for i in range(len(categories))]
        ax.bar(x, values, width=.224, color=color, label=name)
        for xi, v in zip(x, values):
            shown = Decimal(str(v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            ax.text(xi, v + 2.2, str(shown), color=INK, ha="center", fontsize=8, va="bottom")
    ax.set(xticks=range(len(categories)), xticklabels=categories, yticks=range(0, 101, 25),
           ylim=(0, 108), xlim=(-.51, len(categories)-.49), ylabel=ylabel)
    fig.legend(loc="center", bbox_to_anchor=(.52, .738), ncol=3, fontsize=8.6,
               handlelength=1.35, handletextpad=.5, columnspacing=1.75)


def member_plot(args):
    rows = indexed("c4", "form", "scenario", "policy")
    if len(rows) != 48:
        raise ValueError("Expected six scenarios, four states and two update policies")
    first, shared, width = [], [], []
    for form in ("healthy", *FORMS):
        a = [rows[form, s, "shared"] for s in SCENARIOS]
        b = [rows[form, s, "width"] for s in SCENARIOS]
        for ra, rb in zip(a, b):
            for k in ("target", "both", "n"):
                if ra[k] != rb[k]:
                    raise ValueError(f"Inconsistent {k} for the same forecasts")
            for r in (ra, rb):
                if not (int(r["n"]) == 10000 and 0 <= int(r["bad"]) <= int(r["writes"]) <= 10000):
                    raise ValueError("Invalid update counts")
                if form != "healthy" and not 0 <= int(r["tight"]) <= int(r["writes"]):
                    raise ValueError("Complete updates must have been executed")
        if form == "healthy":
            continue  # target has a different meaning for healthy cases (false alarms)
        for series, source, k in ((first, a, "target"), (shared, a, "tight"), (width, b, "tight")):
            series.append(100 * sum(int(r[k]) for r in source) / sum(int(r["n"]) for r in source))
    fig, ax = base("Locating all damaged members and updating stiffness",
                   "G100   /   C4 simulation   ·   9 stations, 8 loads   ·   60,000 cases per damage count")
    bars(fig, ax, ("One member", "Two members", "Three members"),
         [("Exact first choice", first), ("Shared update", shared), ("Bounded update", width)],
         "Share of all cases (%)")
    finish(fig, "multi_member",
           "Updates must cover all and only the true members, with every loss estimate within 5 percentage points.", args)


def coverage_plot(args):
    counts = indexed("coverage", "study", "members")
    fig, ax = base("How many distinct damage sets were tested?",
                   "G100   /   C3 and C4 combined   ·   75 members   ·   70,000 cases per damage count", 3.5)
    fig.subplots_adjust(left=.19, right=.774, bottom=.235, top=.72)
    for j in range(1, 4):
        r = counts["union", str(j)]
        n, m = int(r["distinct"]), comb(75, j)
        a, b = (int(counts[k, str(j)]["distinct"]) for k in ("C3", "C4"))
        if not (int(r["cases"]) == 70000 and int(r["possible"]) == m and
                max(a, b) <= n <= min(m, a + b) and 0 <= int(r["singletons"]) <= n):
            raise ValueError(f"Invalid union for {j} members")
        y = j - 1
        ax.barh(y, 100, height=.5, color="#E5EDF3")
        p = 100*n/m
        ax.barh(y, p, height=.5, color=BLUE if j < 3 else TEAL)
        ax.text(p - 2.3, y, f"{p:.2f}%", color="white", weight="bold", va="center", ha="right")
        ax.text(1.035, y, f"{n:,} / {m:,}", transform=ax.get_yaxis_transform(), va="center")
    ax.set(xlim=(0, 100), ylim=(2.5, -.5), yticks=(0, 1, 2),
           yticklabels=("One member", "Two members", "Three members"),
           xticks=range(0, 101, 25), xlabel="Distinct sets tested / possible sets (%)")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["left"].set_visible(False)
    finish(fig, "combination_coverage",
           "Repeated trials of the same locations count once. Coverage describes the sample, independent of predictions.", args)


def repeats_plot(args):
    data = indexed("station", "scope", "method")
    fig, ax = base("Correlated repeats can inflate false alarms",
                   "G100   /   One XYZ station   ·   384 readings   ·   262,144 healthy cases per design")
    fig.subplots_adjust(left=.303, right=.963, top=.67, bottom=.215)
    ax.axvline(5, color=MUTED, ls=(0, (3, 3)), lw=1)
    for off, loads, color, marker in ((-.165, 4, BLUE, "s"), (.165, 8, RUST, "o")):
        for j, case in enumerate(("I", "U", "R")):
            row = data["healthy", case + str(loads)]
            n = int(row["n"])
            v = 100*int(row["success"])/n
            a, b = 100*float(row["lo"]), 100*float(row["hi"])
            if n != 262144 or not 0 <= a <= v <= b <= 100:
                raise ValueError("Expected the archived healthy population and bounds")
            label = f"{loads} loads × {64 // loads} pairs" if not j else None
            ax.errorbar(v, j+off, xerr=[[v-a], [b-v]], fmt=marker, color=color, ms=3.3, lw=1.1,
                        capsize=2.5, label=label)
            ax.text(max(6.4, b+1.25), j+off, f"{v:.2f}%", va="center", fontsize=8.6, color=color)
    ax.set(xticks=range(0, 51, 10), xlim=(0, 50), ylim=(2.5, -.5), yticks=(0, 1, 2),
           yticklabels=("Independent repeats", "Correlated repeats\nOriginal calibration",
                        "Correlated repeats\nRecalibrated"), xlabel="Healthy false alarm rate (%)")
    ax.tick_params(axis="y", length=0, pad=8, labelsize=8.8)
    fig.legend(loc="center", ncol=2, bbox_to_anchor=(.55, .737), fontsize=9)
    finish(fig, "repeated_measurements",
           "Repeat correlation is 0.10 in the last two rows. Whiskers show simultaneous 95% intervals. Target ≤5%.", args)


def bands_plot(args):
    data = indexed("bands", "band", "method")
    bands = ("35-48", "10-110", "70-99")
    series = []
    for method, label in (("FE2", "Two-mode FE"), ("data", "Data only"), ("coupled2", "Coupled")):
        rows = [data[b, method] for b in bands]
        if any(int(r["n"]) != 24 or float(r["median"]) < 0 for r in rows):
            raise ValueError("Invalid condition count or median error")
        series.append((label, [100 * float(r["median"]) for r in rows]))
    fig, ax = base("Predicting two hidden vibration channels",
                   "Lab truss   /   24 replacement conditions   ·   One group held out at a time")
    bars(fig, ax, [b.replace("-", "–") + " Hz" for b in bands], series, "Median relative error (%)")
    finish(fig, "channel_reconstruction",
           "Channels 2–4 predict channels 1 and 5. Frequency bands overlap. Lower error indicates a closer match.", args)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--svg", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLES):
        for fn in (layout, member_plot, coverage_plot, repeats_plot, bands_plot):
            fn(args)


if __name__ == "__main__":
    main()
