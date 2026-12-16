"""Read-only denominator, digest and finite-difference checks on the saved evidence."""
import csv
import json
from itertools import product
from statistics import median
import math
from validate import HERE, CASES, POINTS, GRID, STEPS, DEV, SOURCE, sha, require


def audit():
    receipt = json.loads((HERE/"summary.json").read_bytes())
    expected = {"states": 81, "matrices": 18, "tangents": 144, "duality": 36,
                "mechanism": 6, "controls": 37, "clusters": 8, "mapdl": 4,
                "alignment": 144, "signed_adjoint": 2}
    files = {p.name for p in HERE.glob("*.py")} | {k+".csv" for k in expected}
    require(set(receipt["files"]) == files, "manifest")
    for name in files:
        require(sha(HERE/name) == receipt["files"][name], name)
    require(receipt["cases"] == CASES and set(receipt["dev_inputs"]) == set(CASES), "scope")
    for tag in CASES:
        require(sha(DEV/tag/"main_x.npz") == receipt["dev_inputs"][tag], tag)
    old = {job+"/"+name for job in ("job01", "job11", "job12", "job13")
           for name in ("result.json", "modal.npz")}
    require(set(receipt["archived_mapdl"]) == old, "archived jobs")
    for name in old:
        require(sha(SOURCE/"apdl"/name) == receipt["archived_mapdl"][name], name)
    tables = {}
    for name, n in expected.items():
        with (HERE/(name+".csv")).open(encoding="utf8", newline="") as fh:
            rows = tables[name] = list(csv.DictReader(fh))
        require(len(rows) == n and all(r["passed"] == "True" for r in rows)
                and receipt["counts"][name] == {"total": n, "failures": 0}, name)
        for row in rows:
            for field in row:
                if field.endswith("_coarse"):
                    base = field.removesuffix("_coarse")
                    coarse, fine = float(row[field]), float(row[base+"_fine"])
                    require(0 <= fine <= min(1e-5, max(.8*coarse, 1e-7)) and
                            row[base+"_pass"] == "True", (name, field))
    for name, param, nums in (("states", "", [0]), ("matrices", "", [0]),
                              ("tangents", "mode", range(1, 9)), ("duality", "case", [0, 1]),
                              ("alignment", "mode", range(1, 9)), ("mechanism", "", [0])):
        rows = tables[name]
        want = set(product(CASES, [""] if name == "mechanism" else "MAG",
                           GRID if name == "states" else POINTS, nums))
        actual = {(r["tag"], r.get("mechanism", ""), float(r["d"]), int(r.get(param, 0)))
                  for r in rows}
        require(want == actual and all(r["member"] == CASES[r["tag"]] for r in rows), name)
    require({(float(r["gap"]), float(r["d"]), int(r["first"]), int(r["last"]))
             for r in tables["clusters"]} ==
            {(gap, d, i, j) for gap, d, (i, j) in product((0., .00025), POINTS,
                                                          [(2, 3), (8, 9)])}, "cluster scope")
    require({(r["job"], r["mode"], int(r["n_roots"]), int(r["primary"]))
             for r in tables["mapdl"]} ==
            {(job, m, 9, 8) for job, m in zip(("job01", "job11", "job12", "job13"), "HMAG")},
            "MAPDL scope")
    require(len({r["control"] for r in tables["controls"]}) == expected["controls"]
            and all(r["expected"] == r["actual"] for r in tables["controls"]), "controls")
    spectra = {(r["tag"], r["mechanism"], float(r["d"])): r for r in tables["states"]}
    for row in tables["tangents"]:
        tag, mech, d = row["tag"], row["mechanism"], float(row["d"])
        def hz(s):
            return float(spectra[tag, mech, round(s, 5)]["f"+row["mode"]+"_Hz"])
        require(hz(d) == float(row["Hz"]), "mode alignment")
        for h, suffix in zip(STEPS, ("_coarse", "_fine")):
            direct = ((4*(hz(h)-hz(0))-(hz(2*h)-hz(0)))/(2*h) if d == 0
                      else (hz(d+h)-hz(d-h))/(2*h))
            exact = float(row["dHz"])
            recomputed = abs(direct-exact)/abs(exact)
            require(abs(recomputed-float(row["raw_Hz"+suffix])) <= 1e-11, "Hz derivative")
        require(math.isclose(float(row["dlam"]), 8*math.pi**2*hz(d)*float(row["dHz"]),
                            rel_tol=1e-9), "lambda to Hz")
    def key(r):
        return (r["tag"], r["mechanism"], r["d"], r["mode"])
    original = {key(row): row for row in tables["tangents"]}
    for row in tables["alignment"]:
        ref = original[key(row)]
        require(all(abs(float(row["aligned_"+part])-float(ref["shape_"+part])) <= 1e-10
                    for part in ("coarse","fine")), "public vs direct aligned stencil")
        if key(row)[:3]==("dev_C2_S1_01","G","0.0") and row["mode"] in ("4","8"):
            require(row["flipped"]=="True" and float(row["raw_h0005"])>1e5 and
                    float(row["mac"])>=.99, "sign discontinuity example")
    require({r["mode"] for r in tables["signed_adjoint"]}=={"4","8"}, "signed rows")
    for row in tables["signed_adjoint"]:
        require(float(row["raw_vjp"])*float(row["aligned_vjp"])<0 and
                max(float(row["dual"]),float(row["sign_error"]))<=1e-8 and
                float(row["fd_error"])<=1e-5, "signed adjoint")
    for col in ("raw_lam", "raw_Hz", "projected_lam", "projected_Hz", "shape"):
        worst = max(float(r[col+"_fine"]) for r in tables["tangents"])
        require(receipt["counts"][col] == dict(total=144, failures=0, max_fine=worst), col)
    for tag in CASES:
        times = [median(float(r[col]) for r in tables[k] if r["tag"] == tag)
                 for k, col in (("states", "forward_s"), ("matrices", "tangent_s"))]
        print(tag, "median forward and eight-mode tangent seconds", times)
    print("Verified", expected)


if __name__ == "__main__":
    audit()
