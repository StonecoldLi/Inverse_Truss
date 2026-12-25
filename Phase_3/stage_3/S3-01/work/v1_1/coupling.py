"""S3-01 1.1 M5. Recompute from named open tables only, with no FE or author code execution."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[4]
S2 = "Phase_3/stage_2/S2-04/"
S3 = "Phase_3/stage_3/"
METHODS = ("physics5", "0a-P5")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def table(text):
    reader = csv.DictReader(io.StringIO(text, newline=""))
    for row in reader:
        yield reader.line_num, row


def fields(row, keys):
    return {k: row[k] for k in keys.split()}


def recovery(text):
    """Line numbers include the header. Keep only the named cases, denominators and relevant outputs."""
    pairs, spots, empty = {}, {}, []
    counts, wrong = Counter(), {m: {} for m in METHODS}
    seen = set()
    for line, r in table(text):
        group, g, j, scope, m = (r[k] for k in "group g j scope method".split())
        key = (group, g, j, m)
        check(key not in seen, key)
        seen.add(key)
        case = (g, j, r["row"])
        if r["interval_empty"] == "1":
            empty.append((line, scope))
        if line in (11, 13158) or key in (("known", "25", "3", "closed"), ("submit", "25", "6", "0a-P3")):
            spots[str(line)] = fields(r, "group g j row scope method member d member_hat d_hat hi coverage interval_empty")
        if scope == "healthy" and m in METHODS:
            counts[m] += 1
            check(r["gate"] == r["published"] == r["wrong_first"], ("healthy", line))
            if r["published"] == "1":
                check(r["member_hat"] and float(r["d_hat"]) == float(r["L1"]), ("healthy L1", line))
                wrong[m][case] = [line, r["member_hat"], r["d_hat"]]
        if scope == "pair" and m == "physics5":
            actual = {r["member"], r["member2"]} & set(r["pool"].split("|"))
            check(len(actual) == 2 if r["in_pool"] == "1" else len(actual) < 2, ("pool", line))
            check(int(r["omitted"]) == int(len(actual) != 2), ("omitted", line))
            pairs[case] = dict(line=line, true_in_pool=len(actual), **fields(
                r, "g j row member d member2 d2 pool in_pool gate pre published member_hat d_hat L1 L1_zero H4 H4_healthy best_r"))
    check(len(seen) == 17160 and len(pairs) == 120, "recovery denominator")
    check(all(counts[m] == 360 and len(wrong[m]) == 18 for m in METHODS), counts)
    check(wrong[METHODS[0]].keys() == wrong[METHODS[1]].keys(), "healthy false-alarm key mismatch")
    return pairs, spots, empty, wrong, dict(counts)


def compute():
    sources = {}

    def read(name, path, locator):
        data = (ROOT / path).read_bytes()
        sources[name] = dict(path=path, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), locator=locator)
        return data.decode("utf-8-sig")

    read("plan", S3 + "S3-01/work/v1_1/plan.md", "§4–5")
    read("review", S3 + "S3-01/review/review.md", "L47–48,111")
    read("ver2", S3 + "前期思考/ver_2/大纲与ver1综合审查及创新研究方案.md", "L134,178,181–182")
    read("audit", S2 + "review/review.md", "L66–73,102–105,189,195,209–210,213")
    read("formula", S2 + "review/independent_audit.py",
         "静态读公式 L142–145,230–236,245–246,486–489,555–556,584–644,734–741,968–980")
    audit = json.loads(read("diagnostic", S2 + "review/audit_summary.json", "check_B L101–135"))["check_B"]
    coupling = list(table(read("coupling", S2 + "review/multi_rod_coupling_audit.csv", "L2–21, g/j/row")))
    where = "L2–17161, group/g/j/method. scope=healthy × physics5/0a-P5, pair × physics5, interval_empty=1, L11/35/206/13158"
    old = recovery(read("E1", S2 + "work/recovery.csv", where))
    pairs, spots, empty, wrong, counts = recovery(read("E2", S2 + "work_v1_0_2/recovery.csv", where))
    check((old[0], *old[2:]) == (pairs, empty, wrong, counts), "cross-version comparison of selected fields")
    check(spots.keys() == old[1].keys() == {"11", "35", "206", "13158"}, "case lines")
    hi0, hi1 = float(old[1]["35"]["hi"]), float(spots["35"]["hi"])
    check(hi0 == math.nextafter(hi1, math.inf) and hi1 == 0.8, "ULP direction")
    check(old[1]["35"]["coverage"] == spots["35"]["coverage"] == "1", "coverage")
    check(empty[0][0] == 206 and len(empty) == 40, "empty intervals")
    lines = dict(old_L35=old[1]["35"], E2=spots, old_minus_new_ulp=(hi0 - hi1) / math.ulp(hi1),
                 empty_rows_by_scope=dict(Counter(scope for _, scope in empty)), empty_row_lines=[l for l, _ in empty])
    healthy = dict(denominator=counts, matched_false_alarms=len(wrong[METHODS[0]]),
                   conditional_mean_d_hat={m: math.fsum(float(v[2]) for v in wrong[m].values()) / len(wrong[m]) for m in METHODS},
                   columns=["g", "j", "row", "physics5_line", "physics5_member_hat", "physics5_d_hat",
                            "0a-P5_line", "0a-P5_member_hat", "0a-P5_d_hat"],
                   matched_rows=[[*key, *wrong[METHODS[0]][key], *wrong[METHODS[1]][key]] for key in wrong[METHODS[0]]])

    diagnostic = {}
    for line, row in coupling:
        case = (row["g"], row["j"], row["row"])
        p = pairs[case]
        check(case not in diagnostic and row["both_in_pool"] == p["in_pool"], ("pair key", line))
        check([row["member1"], row["member2"]] == [p["member"], p["member2"]] and
              [float(row["d1"]), float(row["d2"])] == [float(p["d"]), float(p["d2"])], ("truth match", line))
        diagnostic[case] = dict(audit_line=line, J_rel=[float(row["J1_coupling_rel"]), float(row["J2_coupling_rel"])], **p)
    check(len(diagnostic) == audit["pair_cases_audited"] == 20, "audit denominator")
    peak = max(diagnostic.values(), key=lambda v: max(v["J_rel"]))
    check(peak["J_rel"][1] == audit["max_J_coupling_rel"] and peak["audit_line"] == 6, "max J")
    both = [k for k, p in pairs.items() if p["true_in_pool"] == 2]
    check(len(both) == audit["both_in_pool_count_all_120"] == 1, "both denominator")
    hit = diagnostic[both[0]]
    check(hit["audit_line"] == 15 and hit["line"] == 13316, "pair line")
    check(hit["gate"] == hit["published"] == "0" and not hit["member_hat"] and not hit["d_hat"], "no publication")
    check(hit["L1"] == hit["L1_zero"] and hit["H4"] == hit["H4_healthy"], "zero baseline")
    [d] = audit["both_in_pool_2d_diagnostic"]
    check((str(d["g"]), str(d["j"]), str(d["row"])) == both[0], "diagnostic case")
    for k in (1, 2):
        suffix = "" if k == 1 else "2"
        check(d[f"m{k}"] == hit["member" + suffix] and d[f"d{k}_true"] == float(hit["d" + suffix]), "diagnostic members")
    for a, b in (("best_r", "best_r"), ("L1", "L1"), ("H4_mm", "H4")):
        check(d["s204_physics5_" + a] == float(hit[b]), ("baseline", b))
    l1 = sum(abs(d[f"diag_2d_d{k}_hat"] - d[f"d{k}_true"]) for k in (1, 2))
    check(l1 == d["diag_2d_L1"], "2D L1")
    r1, r2 = float(hit["best_r"]), d["diag_2d_final_r"]
    joint = dict(n_pair=len(pairs), n_both=len(both), n_not_both=len(pairs)-len(both),
                 n_gate=sum(p["gate"] == "1" for p in pairs.values()),
                 n_both_gate=sum(pairs[k]["gate"] == "1" for k in both),
                 audited_pairs=len(diagnostic), max_J_case=peak, both_case=hit,
                 known_pair_diagnostic=d, recomputed_L1=l1, L1_reduction_pct=100*(1-l1/float(hit["L1"])),
                 H4_reduction_pct=100*(1-d["diag_2d_H4_mm"]/float(hit["H4"])),
                 r2_minus_r1=r2-r1, r1_sq_minus_r2_sq=r1**2-r2**2,
                 interpretation="2D 为指定真对的额外诊断，未触发正式发布。L1/H4 的基线为未发布按健康预测。"
                 "H4 为留出载全部自由 Z 位移误差 RMS（mm）。拟合侧比较白化残差范数，"
                 "1D 为发布前最小残差，2D 反增，代入 ver_2 L181 对任何 q≥1 都不过该比较。未执行新选模。")
    return dict(version="1.1", mode="只读归档表和公式，未执行历史代码或重算有限元。行号含表头。", sources=sources,
                review_L48=lines, healthy=healthy, pair=joint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="create coupling.json only if absent")
    args = parser.parse_args()
    output = WORK / "coupling.json"
    result = compute()
    encoded = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if args.build and not output.exists():
        with output.open("xb") as f:
            f.write(encoded)
    check(output.read_bytes() == encoded, "coupling.json mismatch, retained existing file")
    print("OK", result["healthy"]["conditional_mean_d_hat"], {k: result["pair"][k] for k in
          ("n_pair", "n_gate", "n_both_gate", "L1_reduction_pct", "H4_reduction_pct", "r1_sq_minus_r2_sq")})


if __name__ == "__main__":
    main()
