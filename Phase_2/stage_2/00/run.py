"""00 CLI. Only the default run writes the five result tables alongside this file."""
import argparse
import csv
import json
import os
import platform
from collections import Counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import scipy

from pilot00 import CFG, HERE, Pilot, need
from score00 import baseline
from checks00 import controls
from physics00 import physics


def write(name, data):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def sample(role, tag, case):
    p = Pilot(role)
    x, y = p.inputs(tag, case), p.targets(tag, case)
    nodes, members = p.ids(tag)
    i = int(np.argmax(x["continuous_damage"]))
    labels = [node + "." + axis for node in nodes for axis in "XYZ"]
    lock = x["supports"].ravel()
    def first(mask):
        return labels[int(np.flatnonzero(mask)[0])]
    return dict(role=role, tag=tag, load=case, nodes=len(nodes), bars=len(members),
                free=len(y["u"]), fixed=len(y["R"]), member=members[i],
                ends=[nodes[j] for j in x["connectivity"][i]],
                damage=float(x["continuous_damage"][i]), E_nominal_Pa=float(x["E_Pa"][i]),
                force_sum_N=x["actual_force_N"].sum(axis=0).tolist(),
                u_m={first(~lock): float(y["u"][0])}, axial_N={members[i]: float(y["N"][i])},
                reaction_N={first(lock): float(y["R"][0])})


def run(action):
    scores, batches, plans, ref = baseline()
    if action == "score":
        return scores
    checks = controls(batches, plans, ref)
    if action == "test":
        need(all(r["passed"] for r in checks), str([r for r in checks if not r["passed"]]))
        return checks
    write("checks.csv", checks)
    need(all(r["passed"] for r in checks), "see checks.csv")
    samples = []
    splits = {}
    for role, count in CFG["parents"].items():
        p = Pilot(role)
        group = [p.audit(t) for t in p.tags]
        need(Counter(r["mode"] for r in group) == {"H": count, "M": 3*count}
             and len({r["parent"] for r in group}) == count, "split:" + role)
        samples.extend(group)
        splits[role] = len(group)
    physical, direct = physics(Pilot("T"))
    write("samples.csv", samples)
    write("physics.csv", physical)
    write("direct.csv", direct)
    write("baseline.csv", scores)
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                parents=CFG["parents"], role_states=splits, states=Counter(r["mode"] for r in samples),
                audited_C06=len(samples), direct_channels=len(direct), max_rel=max(r["rel"] for r in direct),
                arm=scores[0]["arm"], epoch=scores[0]["epoch"], V_total=scores[0]["total_rel_L2_uN"],
                increments=[{k: r[k] for k in ("role", "channel", "strong_valid", "total", "wins",
                                                "strong_delta_rel_macro")} for r in scores],
                checks_passed=len(checks), output=HERE.relative_to(HERE.parents[2]).as_posix())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("all", "sample", "score", "test"), default="all")
    parser.add_argument("--role", choices=CFG["parents"], default="T")
    parser.add_argument("--tag", default="s00_M_1_2500")
    parser.add_argument("--case", default="C06")
    opts = parser.parse_args()
    result = sample(opts.role, opts.tag, opts.case) if opts.action == "sample" else run(opts.action)
    print(json.dumps(result, indent=2, allow_nan=False))
