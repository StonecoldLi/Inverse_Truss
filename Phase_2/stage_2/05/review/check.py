"""Confirm review regressions against the pre-fix 05 digest list. No upstream solver calls."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from records05 import ROOT, OUT, need, read, write, sha, json, check04
from gate import nominal_model, Mask, layout, forward, observe
import numpy as np

HERE = ROOT/"review"

def audit():
    before = json.loads((HERE/"before.json").read_bytes())
    unchanged = {k:sha(ROOT/k)==h for k,h in before["originals"].items() if not k.endswith(".py")}
    need(len(unchanged)==15 and all(unchanged.values()), "changed historical results: "+
         str([k for k,ok in unchanged.items() if not ok]))
    model = nominal_model("dev_C1_S3_01")
    rows = layout(model, "sparse")
    h = forward(model, "H", {}, "C06")
    p = forward(model, "G", {"1035": .05}, "C06")
    allowed = Mask(model, rows, baseline_visible=True)
    expected = observe(p, allowed, baseline=h)
    trials = {}
    for flag in (True, False, "False", "0", float("nan"), 1, 0, None):
        try:
            mask = Mask(model, rows, baseline_visible=flag)
            trials[repr(flag)] = [mask.key==allowed.key,
                                  np.array_equal(observe(p, mask, baseline=h), expected)]
        except ValueError:
            trials[repr(flag)] = "reject"
        need(trials[repr(flag)] == ([True,True] if flag is True else "reject"), repr(flag))
    need(set(before["baseline_before"])==set(trials), "baseline examples")
    g = read(ROOT/"physics/zero_force_G.csv")
    need(len(g)==3 and {r["mode"] for r in g}==set("MAG"), "gravity cases")
    for r in g:
        need(r["member"]=="2" and r["passed"]=="True" and
             r["strong_N"]==r["strong_u"]=="False" and
             (r["mode"]=="G") == (r["strong_R"]=="True") ==
             (float(r["delta_R_abs"])>float(r["tau_R"])), "zero force")
    changes = {r["mode"]:float(r["delta_R_abs"]) for r in g}
    aligned = read(ROOT/"modal/alignment.csv")
    errors = {r["mode"]:[float(r[k]) for k in ("raw_h0005","aligned_fine")] for r in aligned
              if r["tag"]=="dev_C2_S1_01" and r["mechanism"]=="G" and float(r["d"])==0.
              and r["mode"] in ("4","8")}
    need(set(errors)=={"4","8"} and all(x>1e5 and y<=1e-5 for x,y in errors.values()), "shape FD")
    return dict(baseline_after=trials, gravity_delta_R_N=changes, shape_raw_aligned=errors,
                historical_match=unchanged)

if __name__ == "__main__":
    prior=check04()
    result=audit()
    path=HERE/"regression.json"
    if sys.argv[1:]==["--write"]:
        write(path,result)
    else:
        need(not sys.argv[1:] and json.loads(path.read_bytes())==result,"review receipt")
    need(prior==check04(),"access changed")
    print("Review checks passed: boolean consent, zero-force G, modal alignment, 15 historical output hashes")
