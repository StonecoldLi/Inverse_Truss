"""05.2 development only. Fixed B11-S diagnostics for G0/G1, no fitting or model selection.

First use --record. Default mode computes again and compares with the archive.
Only the five fixed-force keys are considered. W is a separate FE-only self-weight case.
"""
import argparse
import csv
import hashlib
import io
import os
import sys
import warnings
from collections import Counter
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
OUT = HERE / "diagnostic"
sys.path.insert(0, str(STAGE / "03"))
import model03 as b
import numpy as np
from score03 import valid_scores
from view02 import GEOM, IDS

KEYS = ("V", "A", "B", "H", "D")
SEEDS = (11, 29, 47)
CHANNELS = ("u", "N", "R")
TAGS = ("case", "parent", "family", "band", "pattern", "side")
if not __debug__:
    raise RuntimeError("Use Python without -O")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, data, record):
    path = OUT / name
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Archive mismatch, kept {path}")
    elif record:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    else:
        raise FileNotFoundError(path)


def table(name, rows, record):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    save(name, buf.getvalue().encode("utf-8-sig"), record)


def checkpoints():
    refs = [r for r in read(STAGE / "04/direct_heads.csv") if r["distribution"] == "S"]
    assert sorted(int(r["seed"]) for r in refs) == list(SEEDS)
    for r in refs:
        seed = int(r["seed"])
        assert [r[k] for k in ("model","state","slots","preferred","mode","step","index0")] == [
            "B11","H","H+","1","fixed","20000","199"]
        path = (STAGE / "04" / r["weights"]).resolve()
        assert path == STAGE / "03/runs" / f"B11_{seed}.npz"
        blob = path.read_bytes()
        assert hashlib.sha256(blob).hexdigest() == r["weights_sha"]
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            assert int(z["step"]) == 20000
            weights = [z[f"w{i}"][199].copy() for i in range(9)]
        assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in weights)
        assert sum(w.size for w in weights) == 12352
        yield seed, (weights, r["weights_sha"])


def predict(meta, x, F, models):
    # x has exactly the eight original geometry fields. IDs and FE labels never enter B11.
    assert set(x) == set(GEOM) and F.shape == (len(KEYS),x["xyz_m"].size)
    top = np.unique(x["connectivity"][x["member_role"] == "upper_chord"])
    low = np.unique(x["connectivity"][x["member_role"] == "lower_chord"])
    span = np.ptp(x["xyz_m"],axis=0)
    mask = np.zeros(x["xyz_m"].size, int)
    mask[x["fixed"]] = 1
    sx,sy,sz = mask.reshape(-1,3).sum(0)
    local = b.features(x,F)
    assert all(np.isfinite(f).all() for f in local)
    interface = dict(**meta, upper_nodes=len(top), lower_nodes=len(low),
                     span_X_m=span[0], span_Y_m=span[1], span_Z_m=span[2],
                     fixed_X=sx, fixed_Y=sy, fixed_Z=sz, local_finite_keys=len(F),
                     kind_bits="".join(str(int(k)) for k in (sz==4,sx==1,sz>4 and sx>1)))
    if meta["family"] == "T":
        assert len(top) == len(low) == 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            try:
                b.graph(x)
            except ValueError as err:
                assert "zero-size array" in str(err), err
                interface.update(global_usable=0, gate_usable=0, B11="not_applicable",
                                 reason=str(err), warnings=" | ".join(str(w.message) for w in caught))
                return interface, {}
        raise ValueError("T graph unexpectedly succeeded, revisit input compatibility")
    assert len(np.intersect1d(top,low)) == 0 and len(top)+len(low) == len(x["xyz_m"])
    assert min(span[:2]) > 0 and min(len(top),len(low)) > 0
    g = b.graph(x)
    assert all(np.isfinite(v).all() for v in g.values())
    assert np.array_equal(g["g"][1:4], [int(s) for s in interface["kind_bits"]])
    interface.update(global_usable=1, gate_usable=1, B11="diagnostic_only")
    pred = {seed:b.prediction(x,g,F,W,features0=local) for seed,(W,_) in models.items()}
    return interface, pred


def score(meta, x, ids, F, Y, pred, models, record):
    critical = np.argsort(-abs(Y[1]),axis=1,kind="stable")[:,:max(1,int(np.ceil(.05*Y[1].shape[1])))]
    archive = dict(keys=KEYS, **ids, free=x["free"], fixed=x["fixed"],
                   critical_row0=critical, critical_ids=ids["member_ids"][critical])
    rows = []
    for seed,P in pred.items():
        assert all(a.shape == y.shape and np.isfinite(y).all() for a,y in zip(P,Y,strict=True))
        valid = np.logical_and.reduce([np.isfinite(a).all(1) for a in P])
        scores,signed = valid_scores(x,ids,F,Y,P,critical,valid)
        archive[f"signed_N_{seed}"] = signed
        archive.update({f"{q}_{seed}":p for q,p in zip(CHANNELS,P)})
        for i,key in enumerate(KEYS):
            row = dict(**meta, key=key, seed=seed, arm="B11", distribution="S", step=20000,
                       weights_sha=models[seed][1], valid=int(valid[i]))
            if not valid[i]:
                row["reason"] = "nonfinite_prediction"
                row.update({q+"_"+suffix:0 for q in CHANNELS for suffix in ("hit2","hit99","joint")})
            else:
                for name,v in scores.items():
                    row[name] = "" if name.endswith("_R2") and not np.isfinite(v[i]) else v[i]
                # As in 03, choose the first exact maximum. Additionally count ties for z.
                pair = np.zeros((2,F.shape[1]))
                pair[:,x["free"]] = [Y[0][i],P[0][i]]
                z = pair[:,2::3]
                a,d = np.argmax(abs(z),axis=1)
                peak = abs(z[0,a])
                ties = abs(z[0]) >= peak - max(1.e-12,1.e-8*peak)
                row.update(z_abs_peak_diff_m=abs(z[1,d])-peak, z_at_FE_error_m=z[1,a]-z[0,a],
                           z_peak_distance_m=np.linalg.norm(x["xyz_m"][d]-x["xyz_m"][a]),
                           z_ties=int(ties.sum()), z_location_hit=int(ties[d]),
                           critical_count=critical.shape[1])
                for q in CHANNELS:
                    row[q+"_undefined_R2"] = int(row[q+"_R2"] == "")
                    for suffix in ("","_RMSE","_norm","_abs"):
                        assert np.isfinite(row[q+suffix])
            for suffix in ("hit2","hit99","joint"):
                row["all_"+suffix] = int(all(row[q+"_"+suffix] for q in CHANNELS))
            rows.append(row)
    buf = io.BytesIO()
    np.savez_compressed(buf,**archive)
    save(f"predictions/{meta['case']}.npz",buf.getvalue(),record)
    return rows


def summarize(rows):
    # Continuous statistics require the complete matched panel. Counts are actual keys.
    index = {(r["side"],r["parent"],r["seed"],r["key"]):r for r in rows}
    sides = ("primary","control")
    parents = sorted({r["parent"] for r in rows})
    assert len(index) == len(rows) == 360 and set(index) == set(product(sides,parents,SEEDS,KEYS))
    for r in rows:
        peer = "primary" if r["side"] == "control" else "control"
        other = index[peer,r["parent"],r["seed"],r["key"]]
        r["common"] = int(r["valid"] and other["valid"])
    core = ["E",*CHANNELS]
    continuous = core + ["equil","constitutive","reaction","critical_mean_signed","critical_MAE",
                         "critical_max_abs","z_peak_distance_m"] + [q+"_RMSE" for q in CHANNELS]
    counts = [q+"_"+s for q in (*CHANNELS,"all") for s in ("hit2","hit99","joint")]
    groups = {"all":KEYS,"strip":("A","B"),**{k:(k,) for k in KEYS}}
    strata = [(r["band"],r["pattern"]) for r in rows]
    scopes = sorted({(b,p) for band,pattern in strata for b in ("all",band) for p in ("all",pattern)})
    for side,(band,pattern) in product(sides,scopes):
        selected = [p for p in parents if all(k == "all" or index[side,p,11,"V"][field]==k
                    for k,field in ((band,"band"),(pattern,"pattern")))]
        for name,keys in groups.items():
            # Four equal classes: V, (A+B)/2, H, D. No class reweighting after failures.
            weights = [2,1,1,2,2] if name=="all" else np.ones(len(keys))
            for seed in (*SEEDS,"mean"):
                seeds = SEEDS if seed=="mean" else (seed,)
                group = [index[side,p,s,k] for s,p,k in product(seeds,selected,keys)]
                row = dict(side=side,band=band,pattern=pattern,group=name,seed=seed,
                           parents=len(selected),planned=len(group),valid=sum(r["valid"] for r in group),
                           common=sum(r["common"] for r in group))
                for k in counts:
                    row[k] = sum(r[k] for r in group)
                if row["common"] == row["planned"]:
                    for q in CHANNELS:
                        for suffix in ("near","undefined_R2"):
                            row[q+"_"+suffix] = sum(r[q+"_"+suffix] for r in group)
                    row["z_location_hits"] = sum(r["z_location_hit"] for r in group)
                    values = np.array([[r[k] for k in continuous] for r in group]).reshape(
                        len(seeds),len(selected),len(keys),-1)
                    per_parent = np.average(values,axis=2,weights=weights)
                    row.update(zip(continuous,per_parent.mean(axis=1).mean(axis=0)))
                    # Raw key quantiles and four-class parent quantiles stay separate.
                    for suffix,prob in (("median",.5),("P95",.95)):
                        key_q = np.quantile(values[:,:,:,:4],prob,axis=(1,2)).mean(0)
                        graph_q = np.quantile(per_parent[:,:,:4],prob,axis=1).mean(0)
                        for j,k in enumerate(core):
                            row[k+"_"+suffix] = key_q[j]
                            row[k+"_parent_"+suffix] = graph_q[j]
                yield row


def main(record):
    roster = [{k:r[k] for k in TAGS} for r in read(HERE/"families.csv")]
    assert len(roster) == len({r["case"] for r in roster}) == 48
    assert len({r["parent"] for r in roster}) == 24
    assert Counter((r["parent"],r["side"]) for r in roster) == Counter(
        product({r["parent"] for r in roster},("primary","control")))
    models = dict(checkpoints())
    scores, coverage = [], []
    for meta in roster:
        assert meta["family"] in ("G1","T") and Path(meta["case"]).name == meta["case"]
        with np.load(HERE/"arrays"/(meta["case"]+".npz"),allow_pickle=False) as z:
            keys = list(z["keys"])
            assert len(keys)==len(set(keys)) and set(KEYS)<=set(keys)
            ix = [keys.index(k) for k in KEYS]
            x = {k:z[k] for k in GEOM}
            F = z["F"][ix]
            interface,pred = predict(meta,x,F,models)
            coverage.append(interface)
            if pred:
                Y = [z[q][ix] for q in CHANNELS]
                ids = {k:z[k] for k in IDS}
                scores.extend(score(meta,x,ids,F,Y,pred,models,record))
    assert sum(r["global_usable"] for r in coverage) == 24
    summary = list(summarize(scores))
    table("interface.csv",coverage,record)
    table("scores.csv",scores,record)
    table("summary.csv",summary,record)
    print("B11-S fixed 20000, 24 grid configurations eligible. 24 T configurations ineligible.")
    for r in summary:
        if r["band"] == r["pattern"] == r["group"] == "all" and r["seed"] == "mean":
            print({k:r.get(k) for k in ("side","planned","valid","common","E",*CHANNELS,"all_joint")})
    if not all(r["common"] for r in scores):
        raise ValueError("Incomplete fixed-force pair coverage. Inspect diagnostic/scores.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    main(parser.parse_args().record)
