"""Aggregate L1 zero-shot target_test metrics into markdown tables.

Usage:
    python damage_inverse_framework_2/scripts/aggregate_l1.py --root <workspace> --mode probe
    python damage_inverse_framework_2/scripts/aggregate_l1.py --root <workspace> --mode full
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

KEYS = [
    "state_nll",
    "state_brier",
    "damage_average_precision",
    "damage_auroc",
    "damage_ece_10bin",
    "expected_damage_mae_damaged",
    "interval_90_coverage",
    "topk_recall_at_true_count",
    "f1_at_threshold",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=["probe", "full"], required=True)
    args = parser.parse_args()
    base = args.root / "damage_inverse_framework_2" / "runs" / (
        "l1_probe" if args.mode == "probe" else "l1_zero_shot"
    )
    rows: dict[str, dict[str, float]] = {}
    for metrics_file in sorted(base.glob("topo*_*/target_test_metrics.json")):
        name = metrics_file.parent.name  # e.g. topo3_gnn
        data = json.loads(metrics_file.read_text(encoding="utf-8"))["metrics"]
        rows[name] = {k: data[k] for k in KEYS}
    if not rows:
        print("no metrics found under", base)
        return
    order = sorted(rows)
    for model in ("gnn", "mlp"):
        print(f"## {model.upper()} ({args.mode})")
        print("| topo | " + " | ".join(KEYS) + " |")
        print("| --- | " + " | ".join("---" for _ in KEYS) + " |")
        for name in order:
            if not name.endswith(model):
                continue
            topo = name.split("_")[0]
            vals = " | ".join(f"{rows[name][k]:.4f}" for k in KEYS)
            print(f"| {topo} | {vals} |")
        print()
    summary = {name: rows[name] for name in order}
    out = base / f"l1_{args.mode}_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("summary written:", out)


if __name__ == "__main__":
    main()
