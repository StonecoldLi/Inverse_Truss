"""S3-01 v1.1 开放总表及公式复算。默认只核对，--build 只可新建 arithmetic.json。"""
import argparse
import csv
import hashlib
import json
import math
import re
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

from scipy.optimize import brentq
from scipy.special import betainc, roots_legendre


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
S3 = "Phase_3/stage_3/"
S2 = "Phase_3/stage_2/"
REVIEW = S3 + "S3-01/review/"
INPUTS = {
    "outline": (S3 + "S3-01/work/outline_delta.md", "34,38-41,47-50,52,70-72"),
    "refine": (S2 + "S2-06/work/refine/overall.csv", "1,4,8"),
    "transfer": (S2 + "S2-06/work/transfer/overall.csv", "1,2,9,10,17"),
    "continuous": (S2 + "S2-06/work/continuous/overall.csv", "1,3,6,7,9,12,13"),
    "todo": (S3 + "astra_phase3_stage3_todo_v1.0_20261225.md", "168"),
    "meters": (S2 + "S2-05/work/meters.py", "4-16"),
    "local": (S2 + "S2-05/work/local.py", "30-37"),
    "review": (REVIEW + "review.md", "58-61,74-78,113,160"),
    "supp": (REVIEW + "supplementary_checks.json", "28-133"),
    "ind": (REVIEW + "independent_audit.json", "186,352-359"),
}
TAILS = {"refine": 48, "transfer": 64, "continuous": 48}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def load_inputs():
    docs, manifest = {}, {}
    for name, (path, lines) in INPUTS.items():
        raw = (ROOT / path).read_bytes()
        manifest[name] = dict(path=path, lines=lines, sha256=hashlib.sha256(raw).hexdigest())
        docs[name] = raw.decode("utf-8-sig")
    return docs, manifest


def cp(count, n, tail, lower):
    """按二项分布尾概率的正则不完全 beta 表达式求根，不调用归档算法。"""
    require(0 < count < n, "本表只登记内部计数")
    if lower:
        def residual(p):
            return betainc(count, n - count + 1, p) - tail
    else:
        def residual(p):
            return betainc(n - count, count + 1, 1 - p) - tail
    return brentq(residual, 0, 1, xtol=1e-15, rtol=1e-15)


def intervals(docs, supp):
    rows = {}
    for batch in TAILS:
        reader = csv.DictReader(docs[batch].splitlines())
        for row in reader:
            key = row["cfg"] if batch == "refine" else row["design"] + "/" + row["mode"]
            require((batch, key) not in rows, f"重复键 {batch} {key}")
            rows[batch, key] = (reader.line_num, row)
    original = docs["outline"].splitlines()
    require("60,000" in original[33] and "0.05/48" in original[33], "投影分母或尾额")
    require(re.findall(r"0.05/(\d+)", original[51]) == ["48", "64", "48"], "三批尾额")
    checked = []
    for line, batch, mode, source_lines in (
        (38, "continuous", "B_proj", (6, 12)),
        (39, "continuous", "B_loadproj", (7, 13)),
        (47, "refine", "", (4, 8)),
        (48, "transfer", "matched", (2, 10)),
        (49, "transfer", "load_project", (9, 17)),
        (50, "continuous", "B_cont", (3, 9)),
    ):
        projection = line < 47
        decimals = 2 if projection else 3
        for i, design in enumerate(("z_55", "xyz_35")):
            key = design + ("/" + mode if mode else "")
            src, row = rows[batch, key]
            require(src == source_lines[i], f"行键变动 {batch} {key}")
            dst = line + 2 * i if projection else line
            target = original[dst - 1]
            require((mode or batch) in target, f"表行标签 L{dst}")
            printed = re.findall(r"(\d+\.\d+)%", target)
            require(len(printed) == (2 if projection else 4), f"列数 L{dst}")
            n, h = int(row["n"]), int(row.get("h", row["n"]))
            x, y = int(row["hit"]), int(row["fp"])
            require(n == h == (200000 if batch == "refine" else 60000), f"分母 {batch} {key}")
            require(abs(y / h - float(row["fp_rate"])) < 1e-13 and
                    abs(x / n - float(row["hit_rate"])) < 1e-13, f"率与计数 {batch} {key}")
            if projection:
                require(f"| {x:,} | {y:,} |" in target, f"表列计数 L{dst}")
            else:
                require(f"| {n:,} |" in target, f"表列分母 L{dst}")
            tail = 0.05 / TAILS[batch]
            for j, (field, count, size) in enumerate((("hit_lo", x, n), ("fp_hi", y, h))):
                old = printed[j if projection else 2 * j + i]
                value = cp(count, size, tail, j == 0)
                require(abs(value - float(row[field])) < 1e-12, f"端点不符 {batch} {key} {field}")
                display = f"{Decimal(row[field]) * 100:.{decimals}f}"
                require(display == f"{100 * value:.{decimals}f}", f"显示不符 {batch} {key} {field}")
                checked.append(dict(batch=batch, key=key, csv_line=src, outline_line=dst,
                                    field=field, count=count, denominator=size,
                                    tail=f"0.05/{TAILS[batch]}", csv_probability=row[field],
                                    solved_pct=100 * value, old_pct=old, corrected_pct=display,
                                    change=old != display))
    # 在整数复算和原稿比对之后才用独审数字交叉核对。
    review = supp["outline_delta_L47_50_rounding_audit"]
    ref = {(r["batch"], r["key"]): r for r in review}
    require(len(checked) == 24 and len(ref) == len(review) == 8, "行数")
    for point in checked:
        if point["outline_line"] >= 47:
            r = ref[point["batch"], point["key"]]
            name = point["field"]
            require(abs(point["solved_pct"] - r[f"exact_{name}_pct"]) < 1e-10 and
                    point["corrected_pct"] == r[f"round3_{name}"] and
                    point["old_pct"] == r[f"outline_delta_{name}"], f"独审差异 {point}")
    differences = [p for p in checked if p["change"]]
    require(len(differences) == 1 and differences[0]["outline_line"] == 49 and
            differences[0]["key"] == "z_55/load_project" and differences[0]["field"] == "hit_lo",
            f"修订差异变化 {differences}")
    return {"method": "二项尾反解 CP，概率绝对容差 1e-12。归档概率乘 100 后一次舍入，另核反解值同位显示。",
            "refine_denominator": "原表无 h 列，按原文 L47 两组各 200000，复核 fp_rate = fp / 200000。",
            "projection_endpoints": 8, "other_endpoints": 16, "changed": len(differences),
            "endpoints": checked}


def narrow_peak(docs, supp):
    source = docs["todo"].splitlines()[167]
    require("d∈[0.10,0.25]" in source and "1000(d−0.175)" in source, "清单 L168 反例变化")
    # u = 1000(d - 0.175) ∈ [-75,75]。整段 GL8 时 d = 0.175 + 0.075 x。
    analytic = math.sqrt(2 * math.pi) * math.erf(75 / math.sqrt(2)) / 150
    nodes, weights = roots_legendre(8)
    gl8 = math.fsum(w * math.exp(-0.5 * (75 * z) ** 2) for z, w in zip(nodes, weights)) / 2
    ref = supp["narrow_peak_gl8_check"]
    require(math.isclose(analytic, ref["analytic_mean"], rel_tol=1e-13) and
            math.isclose(gl8, ref["gl8_mean"], rel_tol=1e-11), "窄峰独审差异")
    return {"source": "todo L168 / review L113 / supp narrow_peak_gl8_check",
            "analytic_formula": "sqrt(2*pi)*erf(75/sqrt(2))/150",
            "analytic_mean": analytic, "whole_interval_gl8_mean": gl8,
            "gl8_over_analytic": gl8 / analytic,
            "limit": "相对误差为 1 减上列比值。该例排除整段固定 8 点的普遍精度保证，未估计真实任务误差。"}


def noise(docs):
    for label, tokens in (("meters", ("v=a*e[:1]+b*e[1:]", "5*(a*v[:,:,4:5]+b*v[:,:,:4])")),
                          ("local", ("c = raw[:, 1] - raw[:, 0]", "w = raw[:, 2] - raw[:, 0]",
                                     "diff = (w - c).mean(axis=0)"))):
        require(all(t in docs[label] for t in tokens), f"{label} 公式变化")
    # 四片线性组合 q 的同帧方差，由独立同方差的 e 逐项合并。
    # 对每片独有项与全片共有项，跨轮协方差矩阵均为 0.1 J + 0.9 I。
    results = []
    rho = F(1, 10)
    for rounds, states, case in ((1, [1], "1frame"), (10, [1], "10round_1state"),
                                 (10, [0, -1, 1], "10round_2load_diff")):
        round_factor = rho + (1 - rho) / rounds
        for name, q in (("mean", [F(1, 4)] * 4), ("halfdiff", [F(1, 2), F(-1, 2), 0, 0])):
            spatial = rho * sum(q) ** 2 + (1 - rho) * sum(t*t for t in q)
            variance = 25 * spatial * round_factor * sum(c*c for c in states)
            results.append(dict(metric=f"std_{name}_{case}", gauge_weights=list(map(float, q)),
                                rounds=rounds, variance_microstrain2=float(variance),
                                std_microstrain=math.sqrt(variance)))
    ref = json.loads(docs["ind"])["s205"]["meters_exact"]
    for r in results:
        require(abs(r["std_microstrain"] - ref[r["metric"]]) < 1e-12, f"独审标准差差异 {r}")
    return {"source": "meters L8–13 / local L33–37 / review L74–78 / ind s205.meters_exact",
            "formula": "25 [0.1(sum q)^2 + 0.9 sum(q^2)] [0.1 + 0.9/R] sum(c^2)",
            "state_weights": "单帧和十轮一载均取单个状态。两载差的零载、第一载、第二载系数依次为 0,-1,+1。",
            "limit": "只计四片随机噪声，不含端距项。半差消去同帧共模，片别跨轮相关分量仍保留。未检验现场温漂。",
            "statistics": results}


def compare(a, b, path="$"):
    if isinstance(a, float):
        require(math.isclose(a, b, rel_tol=1e-11, abs_tol=0), f"浮点差异 {path}")
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), f"字段差异 {path}")
        for k in a:
            compare(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        require(len(a) == len(b), f"行数差异 {path}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]")
    else:
        require(a == b, f"值变化 {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    docs, manifest = load_inputs()
    supp = json.loads(docs["supp"])
    output = dict(version="S3-01 v1.1", inputs=manifest, cp=intervals(docs, supp),
                  narrow_peak=narrow_peak(docs, supp), noise=noise(docs))
    path = HERE / "arithmetic.json"
    if args.build and not path.exists():
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(output, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
    compare(output, json.loads(path.read_text(encoding="utf-8")))
    print("OK: 24 CP endpoints, 1 display correction (L49), GL8 counterexample, 6 noise SDs.")


if __name__ == "__main__":
    main()
