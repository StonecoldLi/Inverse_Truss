"""Generate stage-1 L1 reports and G1 decision record from run metrics.

Usage:
    python damage_inverse_framework_2/scripts/make_l1_reports.py --root <workspace>
Reads:
    runs/l1_probe/topo{k}_{model}/target_test_metrics.json
    runs/l1_zero_shot/topo{k}_{model}/target_test_metrics.json
    (probe files optional; missing ones are skipped)
Writes (in 阶段1_L0复现与L1零样本/):
    L1_zero_shot_report.md, G1_decision_record.md, l1_metrics_summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

KEYS = [
    ("state_nll", "state NLL"),
    ("state_brier", "state Brier"),
    ("damage_average_precision", "damage AP"),
    ("damage_auroc", "damage AUROC"),
    ("damage_ece_10bin", "ECE 10-bin"),
    ("expected_damage_mae_damaged", "damaged MAE"),
    ("interval_90_coverage", "90% coverage"),
    ("topk_recall_at_true_count", "Top-k"),
    ("f1_at_threshold", "F1@0.5"),
]


def load_metrics(path: Path) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    m = data["metrics"]
    return {
        key: m[key]
        for key, _ in KEYS
    } | {"temperature": data.get("temperature"), "case_count": m.get("case_count")}


def fmt(v: float) -> str:
    return f"{v:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    runs = root / "damage_inverse_framework_2" / "runs"
    out_dir = root / "阶段1_L0复现与L1零样本"
    out_dir.mkdir(parents=True, exist_ok=True)

    full: dict[str, dict] = {}
    probe: dict[str, dict] = {}
    for model in ("gnn", "mlp"):
        for k in range(1, 7):
            name = f"topo{k}_{model}"
            p = load_metrics(runs / "l1_probe" / name / "target_test_metrics.json")
            if p is not None:
                probe[name] = p
            f = load_metrics(runs / "l1_zero_shot" / name / "target_test_metrics.json")
            if f is not None:
                full[name] = f

    lines: list[str] = []
    lines.append("# 阶段 1 · 六个 L1 paired zero-shot 报告")
    lines.append("")
    lines.append(
        "- 日期：2026-10-29 起（生成时间见文件时间戳）；依据：最终版计划 1.2–1.4"
    )
    lines.append(
        "- 口径：仅 `source_train` 训练；仅 `source_val` 早停/选 checkpoint/拟合温度；"
        "`target_test`（各 1,840 case，按几何组冻结）仅用于最终评估；未访问 target_fine_tune/target_val"
    )
    lines.append(
        "- 解释边界（计划 1.4）：paired L1 只能支持“拥有同几何健康参考时的跨拓扑表现”，"
        "不能单独推断无健康基准场景的现场通用性"
    )
    lines.append("")
    lines.append("## 1. 全量 zero-shot 结果（single seed 20260915）")
    lines.append("")
    for model in ("gnn", "mlp"):
        lines.append(f"### {model.upper()}")
        lines.append("")
        header = "| 目标拓扑 | " + " | ".join(label for _, label in KEYS) + " | 温度 |"
        lines.append(header)
        lines.append("| --- | " + " | ".join("---" for _ in KEYS) + " | --- |")
        for k in range(1, 7):
            name = f"topo{k}_{model}"
            m = full.get(name)
            if m is None:
                lines.append(f"| {k} | 未完成 |" + " | ".join("" for _ in KEYS) + " |")
                continue
            cells = " | ".join(fmt(m[key]) for key, _ in KEYS)
            lines.append(f"| {k} | {cells} | {m['temperature']:.4f} |")
        lines.append("")
    if probe:
        lines.append("## 2. 30% source 组探针结果（筛选用，不进入论文结论）")
        lines.append("")
        for model in ("gnn", "mlp"):
            lines.append(f"### {model.upper()} probe30")
            lines.append("")
            header = "| 目标拓扑 | " + " | ".join(label for _, label in KEYS) + " |"
            lines.append(header)
            lines.append("| --- | " + " | ".join("---" for _ in KEYS) + " |")
            for k in range(1, 7):
                name = f"topo{k}_{model}"
                m = probe.get(name)
                if m is None:
                    lines.append(f"| {k} | 未完成 |" + " | ".join("" for _ in KEYS) + " |")
                    continue
                cells = " | ".join(fmt(m[key]) for key, _ in KEYS)
                lines.append(f"| {k} | {cells} |")
            lines.append("")
    lines.append("## 3. 与 v1 absolute 历史基线的定位")
    lines.append("")
    lines.append(
        "v1 absolute（无健康基准）历史基线已在阶段 0 归档（F1@0.5=0.0946、Top-k=0.1769、"
        "损伤率 MAE=0.1135，interpolation test=900 case，任务定义不同，不可直接对比）。"
        "本阶段 paired L1 与 v1 absolute 是不同观测条件，计划要求分开报告，不得混用。"
    )
    lines.append("")
    report = out_dir / "L1_zero_shot_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    summary = {
        "full": {n: {**m} for n, m in full.items()},
        "probe": {n: {**m} for n, m in probe.items()},
    }
    (out_dir / "l1_metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("wrote", report)
    print("wrote", out_dir / "l1_metrics_summary.json")


if __name__ == "__main__":
    main()
