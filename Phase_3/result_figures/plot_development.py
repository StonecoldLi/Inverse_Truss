"""Reproduce Phase 3 development figures from aggregate counts, without trial packets."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
LAYOUTS = {"z_55": "Z55", "xyz_35": "XYZ35"}
FAMILIES = {"C1": ("#B65424", "^"), "C2": ("#28639E", "o"), "F1": ("#008275", "s")}
MODES = ("A_cont", "B_cont", "A_disc", "B_disc")
TAILS = ("4", "2", "1", "0.5", "0.2", "0.1", "0.05")
BLUE, TEAL, ORANGE = "#275F99", "#007C71", "#B65424"
INK, MUTED, GRID = "#172F46", "#445E72", "#DAE3E9"
COUNTS = ("h", "fp", "n", "hit")
RANK = ("design", "mode", *COUNTS, "unique", "fp_lo", "fp_hi", "hit_lo", "hit_hi")
PARENTS = ("design", "family", *COUNTS)
WRITES = ("design", "q_pct", "nH", "nD", "H_alarm", "D_R3", "D_R1",
          "H_write", "D_wrong", "D_right", "D_H4_p95")
TABLES = ("ranking.csv", "structures.csv", "updates.csv")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def compact(rows, keys):
    return [{k: row[k] for k in keys} for row in rows]


def extract(root):
    """Select anonymous summaries from an existing local Phase_3 archive."""
    cont = root / "stage_2/S2-06/work/continuous"
    family = {r["g"]: r["family"] for r in read(root / "stage_3/S3-01/work/split.csv")}
    ranking = [r for r in read(cont / "overall.csv") if r["mode"] in MODES]
    graphs = []
    by_graph = read(cont / "by_graph.csv")
    for layout in LAYOUTS:
        rows = [r for r in by_graph
                if r["mode"] == "B_cont" and r["design"] == layout]
        if len({r["g"] for r in rows}) != 30:
            raise ValueError("Expected 30 distinct development structures per layout")
        graphs.extend(dict(r, family=family[r["g"]]) for r in rows)
    writes = [r for r in read(root / "stage_3/S3-03/work/tradeoff.csv")
              if r["weight"] == "sample" and r["q_pct"] in TAILS]
    return compact(ranking, RANK), compact(graphs, PARENTS), compact(writes, WRITES)


def index(rows, key, levels):
    grouped = {(r["design"], r[key]): r for r in rows}
    if len(grouped) != len(rows) or set(grouped) != {(l, v) for l in LAYOUTS for v in levels}:
        raise ValueError(f"Missing or repeated {key} values")
    return grouped


def check(tables):
    rankings, parents, writes = tables
    rank = index(rankings, "mode", MODES)
    policies = index(writes, "q_pct", TAILS)
    if len(parents) != 60:
        raise ValueError("Expected 30 structures measured under each of two layouts")
    for r in [*rankings, *parents]:
        for key, den in (("fp", "h"), ("hit", "n")):
            if not 0 <= int(r[key]) <= int(r[den]) or int(r[den]) <= 0:
                raise ValueError(f"Invalid {key} count")
            if "mode" in r:
                p = int(r[key]) / int(r[den])
                if not 0 <= float(r[key + "_lo"]) <= p <= float(r[key + "_hi"]) <= 1:
                    raise ValueError(f"Invalid {key} bounds")
                if int(r[den]) != 60000 or not 0 <= int(r["unique"]) <= int(r["hit"]):
                    raise ValueError("Check development denominator and unique hits")
    for layout in LAYOUTS:
        ref = rank[layout, "B_cont"]
        rows = [r for r in parents if r["design"] == layout]
        if any(sum(r["family"] == f for r in rows) != 10 for f in FAMILIES):
            raise ValueError("Expected ten structures per family")
        if any(sum(int(r[k]) for r in rows) != int(ref[k]) for k in COUNTS):
            raise ValueError("Pooled counts disagree with individual structures")
        previous = (int(ref["fp"]), int(ref["unique"]), 60000)
        for q in TAILS:
            row = policies[layout, q]
            for a, b in zip(("nH", "nD", "H_alarm", "D_R3", "D_R1"),
                            ("h", "n", "fp", "hit", "unique")):
                if row[a] != ref[b]:
                    raise ValueError(f"Replay mismatch for {layout}, {q}%, {a}")
            current = tuple(int(row[k]) for k in ("H_write", "D_right", "D_wrong"))
            if q == "4" and current[:2] != previous[:2]:
                raise ValueError("The reference policy must act on eligible first choices")
            if any(not 0 <= x <= y for x, y in zip(current, previous)) or sum(current[1:]) > 60000:
                raise ValueError("A stricter threshold cannot add updates")
            previous = current
    return rank, parents, policies


def frame(title, sub, height, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(7.2, height))
    fig.text(.045, .94, title, weight="bold", fontsize=15, va="top", color=INK)
    fig.text(.045, .852, sub, fontsize=9.3, va="top", color=MUTED)
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.tick_params(length=3, pad=5, color="#8295A5")
    return fig, axes


def save(fig, name, note, args):
    fig.text(.045, .043, note, va="bottom", color=MUTED, fontsize=8.1)
    fig.canvas.draw()
    target = args.out / name
    fig.savefig(target.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(target.with_suffix(".pdf"), metadata={"CreationDate": None}, facecolor="white")
    if args.svg:
        fig.savefig(target.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)


def prior_comparison(rank, args):
    fig, ax = frame("The benefit of integration depends on the true loss",
                    "S2-06   /   30 development structures   ·   60,000 damaged cases per comparison", 4.15)
    fig.subplots_adjust(left=.238, right=.84, top=.674, bottom=.207)
    ax.grid(axis="x", color=GRID, lw=.7)
    ax.axvline(80, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.axhline(1.5, color=GRID, lw=.8)
    labels = []
    for j, (truth, layout) in enumerate((t, l) for t in ("cont", "disc") for l in LAYOUTS):
        label = "10–25%" if truth == "cont" else "10% or 25%"
        labels.append(f"{label}   {LAYOUTS[layout]}")
        values = []
        for method, off, color, marker in (("A", -.13, BLUE, "s"), ("B", .13, TEAL, "o")):
            row = rank[layout, f"{method}_{truth}"]
            x = 100 * int(row["hit"]) / int(row["n"])
            lo, hi = 100 * float(row["hit_lo"]), 100 * float(row["hit_hi"])
            ax.errorbar(x, j + off, xerr=[[x - lo], [hi - x]], fmt=marker, ms=5,
                        color=color, capsize=2.5, lw=1.35, zorder=3)
            values.append(x)
        delta = values[1] - values[0]
        ax.text(1.035, j, f"{delta:+.2f}", transform=ax.get_yaxis_transform(),
                va="center", color=TEAL if delta > 0 else ORANGE, weight="bold")
    ax.set(yticks=range(4), yticklabels=labels, xlim=(70, 84), ylim=(3.48, -.48),
           xticks=range(70, 85, 2), xlabel="Effective top-3 hit rate (%)")
    ax.tick_params(axis="y", length=0, labelsize=8.7)
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], marker=m, ls="", color=c, label=s, markersize=6) for m, c, s in
               (("s", BLUE, "A   Two endpoints"), ("o", TEAL, "B   Integrated response"))]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.223, .735),
               ncol=2, columnspacing=1.35, handletextpad=.4, fontsize=8.8)
    fig.text(.854, .735, "B − A (pp)", color=MUTED, fontsize=8.5, va="center")
    save(fig, "ranking_by_prior", "Whiskers show simultaneous 95% intervals. The dashed line marks 80%.  pp = percentage points.", args)


def structure_plot(parents, args):
    fig, axes = frame("Pooled rates hide differences between structures",
                      "S2-06   /   Continuous loss, method B   ·   Each point represents one development structure", 4.35, 2)
    fig.subplots_adjust(left=.106, right=.962, wspace=.22, top=.64, bottom=.224)
    for ax, (layout, name) in zip(axes, LAYOUTS.items()):
        ax.add_patch(Rectangle((0, 80), 5, 18, color="#E0F2EA", zorder=-2, lw=0))
        ax.axvline(5, color=MUTED, ls=(0, (3, 3)), lw=.85)
        ax.axhline(80, color=MUTED, ls=(0, (3, 3)), lw=.85)
        passed = 0
        for family, (color, marker) in FAMILIES.items():
            rows = [r for r in parents if r["family"] == family and r["design"] == layout]
            x = [100 * int(r["fp"]) / int(r["h"]) for r in rows]
            y = [100 * int(r["hit"]) / int(r["n"]) for r in rows]
            passed += sum(a <= 5 and b >= 80 for a, b in zip(x, y))
            ax.scatter(x, y, c=color, marker=marker, s=29, alpha=.9, edgecolor="white", linewidth=.65,
                       label=family, zorder=3)
        ax.set(xlim=(0, 11), ylim=(59, 98), xticks=(0, 2, 4, 6, 8, 10), yticks=(60, 70, 80, 90))
        ax.set_title(f"{name}     {passed}/30 meet both targets", fontsize=9.6, weight="bold", pad=8)
    axes[0].set_ylabel("Effective top-3 (%)")
    fig.text(.535, .106, "Healthy false alarm rate (%)", ha="center", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Rectangle((0, 0), 1, 1, color="#E0F2EA"))
    fig.legend(handles, [*labels, "Target region"], loc="center", bbox_to_anchor=(.5, .749),
               fontsize=9, ncol=4, columnspacing=2.1, handletextpad=.4)
    save(fig, "structure_variation", "Point estimates for the same 30 structures. Shading marks ≥80% effective hits and ≤5% false alarms.", args)


def update_plot(policies, args):
    fig, ax = frame("Stricter rules block both wrong and correct updates",
                    "S3-03   /   Historical replay   ·   Alarm tail held at 4%   ·   Update tail reduced from 4% to 0.5%", 4.05)
    fig.subplots_adjust(left=.30, right=.959, top=.68, bottom=.22)
    categories = ["Healthy cases\nFalse updates avoided",
                  "Damaged cases\nWrong updates avoided",
                  "Damaged cases\nCorrect updates forgone"]
    ax.axhspan(1.53, 2.45, color="#FAF0E9", zorder=-2)
    for (layout, name), offset, color in zip(LAYOUTS.items(), (-.166, .166), (BLUE, TEAL)):
        baseline, strict = policies[layout, "4"], policies[layout, "0.5"]
        counts = [int(baseline[k]) - int(strict[k]) for k in ("H_write", "D_wrong", "D_right")]
        y = [j + offset for j in range(3)]
        ax.barh(y, counts, height=.246, color=color, label=name)
        for pos, val in zip(y, counts):
            ax.annotate(f"{val:,}", (val, pos), (5, 0), textcoords="offset points",
                        va="center", weight="bold", fontsize=8.7)
    ax.set(yticks=range(3), yticklabels=categories, ylim=(2.45, -.45), xlim=(0, 2590),
           xticks=(0, 500, 1000, 1500, 2000, 2500), xlabel="Fewer updates per 60,000 cases of each type")
    ax.tick_params(axis="y", length=0, labelsize=8.5, pad=10)
    ax.get_yticklabels()[2].set_color(ORANGE)
    ax.legend(ncol=2, loc="center", bbox_to_anchor=(.5, 1.13), fontsize=9.2)
    save(fig, "update_tradeoff", "Alarm decisions and top-3 lists are unchanged. Correct updates decrease by 875 in each layout.", args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Extract tables from a local Phase_3 archive")
    parser.add_argument("--out", type=Path, default=HERE, help="Output directory")
    parser.add_argument("--svg", action="store_true", help="Also export editable SVGs")
    args = parser.parse_args()
    tables = extract(args.archive) if args.archive else [read(HERE / file) for file in TABLES]
    rank, parents, policies = check(tables)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.archive:
        for file, rows in zip(TABLES, tables):
            with (args.out / file).open("w", encoding="utf-8", newline="") as dst:
                writer = csv.DictWriter(dst, fieldnames=tuple(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9.3, "pdf.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": "inverse-truss-phase3", "ps.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.edgecolor": "#8295A5", "axes.spines.right": False, "axes.spines.top": False,
        "xtick.color": INK, "ytick.color": INK, "axes.labelpad": 6, "legend.frameon": False,
    })
    prior_comparison(rank, args)
    structure_plot(parents, args)
    update_plot(policies, args)


if __name__ == "__main__":
    main()
