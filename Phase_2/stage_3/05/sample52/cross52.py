"""05.2 static LINK180 check. Replay is read-only. --execute starts missing jobs.

Uses the 04/cross04.py protocol and the existing APDL adapter for active-model,
load and response joins. Only the sampled primary variants are eligible.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from numpy.linalg import norm

OUT = Path(__file__).resolve().parent
ROOT = OUT / "mapdl"
sys.path.insert(0, str(OUT.parents[3]))
from Phase_2.src.p2_apdl import apdl, runner

KEYS = ("V", "A", "H")
if not __debug__:
    raise RuntimeError("Use Python without -O")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save(file, data, execute):
    assert file == OUT / "mapdl.csv" or file.resolve().is_relative_to(ROOT)
    if file.exists():
        if file.read_bytes() != data:
            raise ValueError(f"Changed artifact, original preserved: {file}")
        return
    if not execute:
        raise FileNotFoundError(file)
    with file.open("xb") as f:
        f.write(data)


def dump(file, obj, execute):
    save(file, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode("utf8"), execute)


def table(file, rows, execute):
    b = io.StringIO(newline="")
    writer = csv.DictWriter(b, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    save(file, b.getvalue().encode("utf-8-sig"), execute)


def sample():
    with (OUT / "families.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["mapdl"] == "1"]
    assert len(rows) == len({r["case"] for r in rows}) == 8
    assert all(r["side"] == "primary" and Path(r["case"]).name == r["case"] for r in rows)
    assert {r["family"] for r in rows} == {"G1", "T"}
    for family in ("G1", "T"):
        cells = {(r["band"], r["pattern"]) for r in rows if r["family"] == family}
        assert len(cells) == 4 and all(len(set(v)) == 2 for v in zip(*cells)), cells
    return sorted(rows, key=lambda r: r["case"])


def prepare(case, job):
    with np.load(OUT / "arrays" / (case + ".npz"), allow_pickle=False) as archive:
        x = {k: archive[k] for k in ("xyz_m", "connectivity", "E_Pa", "area_m2", "length_m",
              "node_ids", "member_ids", "density_kg_m3", "fixed", "free", "keys", "F", "u", "N", "R")}
    n, m = len(x["node_ids"]), len(x["member_ids"])
    keys = x["keys"].tolist()
    assert set(KEYS) <= set(keys) and len(keys) == len(set(keys)), keys
    assert np.array_equal(np.sort(np.r_[x["free"], x["fixed"]]), np.arange(3*n))
    for k, count in (("F", 3*n), ("u", len(x["free"])), ("N", m), ("R", len(x["fixed"]))):
        assert x[k].shape == (len(keys), count) and np.isfinite(x[k]).all(), (case, k)
    i, j = x["connectivity"].T
    assert len(i) == m and min(i.min(), j.min()) >= 0 and max(i.max(), j.max()) < n
    assert np.max(abs(norm(x["xyz_m"][j]-x["xyz_m"][i], axis=1)-x["length_m"])) < 1e-12
    # The APDL adapter requires consecutive 1-based IDs. The position of each
    # original ID in this list plus one gives the APDL ID, for both arrays.
    mapping = {}
    for k in ("node_ids", "member_ids"):
        ids = list(map(int, x[k]))
        assert len(set(ids)) == len(ids) and min(ids) > 0
        mapping[k] = ids
    model = dict(xyz=x["xyz_m"], edges=x["connectivity"], node_ids=np.arange(1, n+1),
                 member_ids=np.arange(1, m+1), mode="H", E=x["E_Pa"], A=x["area_m2"],
                 rho=x["density_kg_m3"], fixed=x["fixed"])
    # No ACEL or other distributed loads. MASS21 in the standard model contributes
    # no applied force in this static check. Each complete F is applied exactly once.
    lines = ["FINISH", "/CLEAR,NOSTART"] + apdl._model(model, "00")
    steps = []
    for h, key in enumerate(KEYS, 1):
        label = f"{h:02d}"
        idx = keys.index(key)
        steps.append((label, key, idx))
        lines += apdl._static(model, label, [x["F"][idx]], False, job + "_" + key)
    deck = ("\n".join(lines + ["/EXIT,NOSAVE", ""])).encode("ascii")
    return x, model, mapping, steps, deck


@contextlib.contextmanager
def mapped(folder):
    """Use a temporary ASCII working directory alias for this MAPDL job only."""
    assert folder.resolve().parent == ROOT
    letter = next(chr(i)+":" for i in range(90, 69, -1) if not runner._mapped(chr(i)+":"))
    tool = str(Path(os.environ["SystemRoot"]) / "System32/subst.exe")

    def subst(arg):
        subprocess.run([tool, letter, arg], capture_output=True, check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)

    subst(str(ROOT))
    target = runner._mapped(letter)
    cwd = Path(letter + "/") / folder.name
    try:
        assert target and cwd.samefile(folder)
        yield cwd
    finally:
        assert runner._mapped(letter) == target and cwd.samefile(folder)
        subst("/D")
        assert not runner._mapped(letter)


def launch(folder, case, deck, mapping, execute):
    receipt = folder / "receipt.json"
    command = [str(runner.EXE), "-b", "-smp", "-np", "1", "-j", folder.name,
               "-i", "input.dat", "-o", "solve.out"]
    if not receipt.exists():
        if not execute:
            raise FileNotFoundError(receipt)
        runner.initialize()
        folder.mkdir(parents=True, exist_ok=False)
        save(folder / "input.dat", deck, True)
        dump(folder / "id_map.json", mapping, True)
        with mapped(folder) as cwd, (folder / "launcher.log").open("xb") as output:
            start = time.perf_counter()
            proc = subprocess.run(command, cwd=cwd, env=dict(os.environ, TEMP=str(cwd), TMP=str(cwd),
                                  ANSYS_LOCK="ON"), stdout=output, stderr=subprocess.STDOUT,
                                  creationflags=subprocess.CREATE_NO_WINDOW, timeout=900)
            dump(receipt, dict(case=case, command=command, code=proc.returncode,
                               seconds=time.perf_counter()-start, executable_sha=runner.EXE_SHA,
                               deck_sha=sha(folder / "input.dat"), log_sha=sha(folder / "solve.out")), True)
    r = json.loads(receipt.read_bytes())
    assert r["case"] == case and r["code"] == 0 and r["command"] == command, r
    assert r["executable_sha"] == runner.EXE_SHA and r["log_sha"] == sha(folder / "solve.out")
    assert r["deck_sha"] == hashlib.sha256(deck).hexdigest() == sha(folder / "input.dat")
    dump(folder / "id_map.json", mapping, False)
    log = (folder / "solve.out").read_text("latin1")
    assert "*** ERROR ***" not in log and "*** FATAL ***" not in log and "2021 R2" in log
    return r["deck_sha"], log.count("*** WARNING ***")


def run(info, job, execute):
    case = info["case"]
    x, model, ids, steps, deck = prepare(case, job)
    folder = ROOT / job
    digest, warnings = launch(folder, case, deck, ids, execute)
    active = apdl._active(folder, model, "00")
    dump(folder / "active.json", active, execute)
    nodes, bars, _, _ = apdl._definitions(model)
    cons = [(nodes[d//3], int(d%3)+1) for d in x["fixed"]]
    rows = []
    for label, key, idx in steps:
        def fetch(name, keys, width):
            return apdl._table(folder / (name + label + ".txt"), keys, width)

        assert np.array_equal(np.loadtxt(folder / ("index"+label+".txt")), [1, 1, 1])
        force = fetch("force", nodes, 3).ravel()
        ref = x["F"][idx]
        applied = apdl._rel(force, ref, 1e-12)
        assert applied <= 1e-10, (case, key, applied)
        U = fetch("u", nodes, 3).ravel()
        assert max(abs(U[x["fixed"]])) <= 1e-12
        reaction = fetch("rf", cons, 1).ravel()
        recovered, native = fetch("bar", bars, 2).T
        near = abs(native) < .001 * max(abs(native))
        row = {k: info[k] for k in ("case", "family", "band", "pattern", "side")}
        row.update(key=key, job=job, step_file=label, deck_sha=digest, warnings=warnings,
                   applied_rel=applied, max_F_abs=max(abs(force-ref)), fixed_force_N=norm(force[x["fixed"]]),
                   native_vs_recovered=apdl._rel(native, recovered, 1e-6), near_native_bars=int(near.sum()),
                   near_native_max_abs_N=max(abs(native[near]-recovered[near]), default=0.))
        for q, value, target, floor in (("u", U[x["free"]], "u", 1e-12), ("N", recovered, "N", 1e-6),
                                        ("native", native, "N", 1e-6), ("R", reaction, "R", 1.)):
            truth = x[target][idx]
            delta = abs(value-truth)
            worst = delta.argmax()
            if target == "N":
                key_id = ids["member_ids"][worst]
            else:
                dof = x["free" if target == "u" else "fixed"][worst]
                key_id = str(ids["node_ids"][dof//3]) + "_" + "XYZ"[dof%3]
            row.update({q+"_rel": apdl._rel(value, truth, floor), q+"_max_abs": max(delta),
                        q+"_id": key_id, q+"_norm": norm(truth), q+"_near": int(norm(truth) <= floor)})
        rows.append(row)
    table(folder / "checks.csv", rows, execute)
    assert all(max(row[q+"_rel"] for q in ("u", "N", "R")) <= 1e-6 for row in rows), (case, rows)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--execute", action="store_true", help="launch only missing MAPDL jobs")
    execute = cli.parse_args().execute
    roster = sample()
    results = []
    for i, info in enumerate(roster, 1):
        print(info["case"], flush=True)
        results.extend(run(info, f"s{i:02d}", execute))
    assert [(r["case"], r["key"]) for r in results] == [(r["case"], k) for r in roster for k in KEYS]
    table(OUT / "mapdl.csv", results, execute)
    print("passed", len(results), {q: max(r[q+"_rel"] for r in results)
                                   for q in ("applied", "u", "N", "native", "R")})


if __name__ == "__main__":
    main()
