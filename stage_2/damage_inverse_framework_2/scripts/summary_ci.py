import json
from pathlib import Path

rows = {}
for model in ("gnn", "mlp"):
    for k in range(1, 7):
        p = Path(f"damage_inverse_framework_2/runs/l1_zero_shot/topo{k}_{model}/group_ci.json")
        ci = json.loads(p.read_text(encoding="utf-8"))["ci"]
        rows[f"topo{k}_{model}"] = {
            name: (v["mean"], v["ci95_low"], v["ci95_high"]) for name, v in ci.items()
        }
out = Path("阶段1_L0复现与L1零样本/l1_group_ci_summary.json")
out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
for name in sorted(rows):
    v = rows[name]
    ap, f1 = v["ap"], v["f1"]
    print(
        f"{name}: AP {ap[0]:.4f} [{ap[1]:.4f},{ap[2]:.4f}] | "
        f"F1 {f1[0]:.4f} [{f1[1]:.4f},{f1[2]:.4f}] | "
        f"Topk {v['topk'][0]:.4f} | MAE {v['mae'][0]:.4f}"
    )
