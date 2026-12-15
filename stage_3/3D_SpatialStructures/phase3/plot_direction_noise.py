"""Plot matched separation gains over independently simulated grid geometries."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--png", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path)
    args = parser.parse_args()
    data = json.loads(args.source.read_text(encoding="utf-8"))
    ratios = data["ratios"]
    summary = data["summary"]
    if not np.all(np.asarray(ratios) > 0):
        raise ValueError("Noise ratios must be positive on a log axis")

    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .75, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(183 / 25.4, 3.6))
    fig.subplots_adjust(left=.145, right=.975, bottom=.18, top=.80)
    series = (("healthy", "From healthy response", "#176d86", "o"),
              ("wrong_region", "From wrong-region damage", "#9b4d26", "s"))
    limits = [0., .25]
    for key, label, color, marker in series:
        points = [summary[str(ratio)]["fixed_gains"][key] for ratio in ratios]
        low, median, high = (np.array([p[field] for p in points]) for field in ("q25", "median", "q75"))
        if not (np.all(np.diff(ratios) > 0) and np.all(low <= median) and np.all(median <= high)):
            raise ValueError("Unexpected ordering of noise ratios or distribution statistics")
        limits.extend([float(low.min()), float(high.max())])
        ax.fill_between(ratios, low, high, color=color, alpha=.14, linewidth=0)
        ax.plot(ratios, median, color=color, linewidth=1.7, marker=marker, markersize=5.2,
                markerfacecolor="white", markeredgewidth=1.3, label=label)
    ax.axhline(0, color="#b1b5b6", linewidth=.75, zorder=0)
    ax.axhline(.25, color="#4e5556", linewidth=1.1, linestyle=(0, (4, 3)), label="Gain screen (+0.25)")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(ratios, ["0.5", "1", "2", "4"])
    ax.set_xlim(.44, 4.53)
    span = max(limits) - min(limits)
    ax.set_ylim(min(limits) - .09 * span, max(limits) + .10 * span)
    ax.set_xlabel("Horizontal-to-vertical noise ratio")
    ax.set_ylabel("Gain in upper-chord separation\n(whitened units)")
    ax.tick_params(direction="out", length=3, width=.7)
    fig.legend(loc="upper center", bbox_to_anchor=(.55, .975), ncols=3, frameon=False, fontsize=8.3,
               handlelength=2.1, columnspacing=1.4)
    fig.text(.145, .865, f"Median and interquartile range across {len(data['development'])} simulated grids",
             fontsize=8.3, color="#4e5556")
    fig.savefig(args.png, dpi=300, facecolor="white")
    if args.audit_dir:
        args.audit_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.audit_dir / "direction_noise.pdf", facecolor="white")
        fig.savefig(args.audit_dir / "direction_noise.svg", facecolor="white")
        fig.savefig(args.audit_dir / "direction_noise.tiff", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
