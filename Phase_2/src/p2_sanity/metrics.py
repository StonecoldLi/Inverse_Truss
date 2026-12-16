"""P2.3-Sanity frozen physical-unit metrics and paired objective (§§5.1–5.2)."""
import math
from collections import defaultdict

import numpy as np

CHANNELS = ("u", "N")
FLOOR = {"u": 1e-12, "N": 1e-6}
SIGNAL = {"u": 1e-6, "N": 10.}
NA = "not_evaluable"


def require(ok, code):
    if not ok:
        raise ValueError(code)


def loss(predictions, targets, arm="B1"):
    """Each state is restored to m and N by the model. All pairs here use fixed loads."""
    import torch
    require(arm in ("B0", "B1") and len(predictions) == len(targets) > 0, "paired_batch")
    terms = []
    for (h, d), (yh, yd) in zip(predictions, targets, strict=True):
        totals, increments = [], []
        for q in CHANNELS:
            s = h["s"+q]
            require(h[q].numel() and h[q].shape == d[q].shape == yh[q].shape == yd[q].shape, "paired_shape")
            totals.extend((((h[q]-yh[q])/s).square().mean(), ((d[q]-yd[q])/s).square().mean()))
            if arm == "B1":
                err = (d[q]-h[q]) - (yd[q]-yh[q])
                increments.append((err/(0.01*s)).square().mean())
        terms.append(sum(totals)/4 + sum(increments)/2)
    return torch.stack(terms).mean()


def _vec(values):
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    a = np.asarray(values, dtype=np.float64)
    require(a.ndim == 1 and a.size and np.isfinite(a).all(), "invalid_metric_vector")
    return a


def _norm(a):
    v = float(np.linalg.norm(a))
    require(math.isfinite(v), "metric_overflow")
    return v


def measure(pred_h, pred_d, y_h, y_d):
    """Inputs are never normalized here. Use FP64 references, including weak channels."""
    row = {}
    for q in CHANNELS:
        ph, pd, h, d = (_vec(a[q]) for a in (pred_h, pred_d, y_h, y_d))
        require(ph.shape == pd.shape == h.shape == d.shape, "metric_alignment")
        row[q+"_count"] = len(h)
        row[q+"_units"] = "m" if q=="u" else "N"
        for which, p, r in (("h",ph,h), ("d",pd,d)):
            err = p-r
            group = which+"_"+q+"_"
            ref = _norm(r)
            den = max(ref, FLOOR[q])
            peak = int(np.argmax(np.abs(err)))
            row.update({group+"norm":ref, group+"denom":den, group+"rel":_norm(err)/den,
                        group+"abs":_norm(err), group+"max_abs":float(abs(err[peak])),
                        group+"worst_index":peak})
        change, pred_change = d-h, pd-ph
        delta, error = _norm(change), _norm(pred_change-change)
        tau = max(SIGNAL[q], .001*row["h_"+q+"_norm"])
        strong = delta > tau
        peak = int(np.argmax(abs(pred_change-change)))
        row.update({q+"_delta":delta, q+"_pred_delta":_norm(pred_change),
                    q+"_tau":tau, q+"_strong":strong, q+"_delta_abs":error,
                    q+"_delta_rel":error/delta if strong else NA,
                    q+"_max_abs":float(abs(pred_change[peak]-change[peak])), q+"_worst_index":peak,
                    q+"_win":strong and error < delta})
    require(all(math.isfinite(v) for v in row.values() if isinstance(v, float)), "metric_nonfinite")
    row.update(dual=row["u_strong"] and row["N_strong"], joint_win=row["u_win"] and row["N_win"],
               nonfinite=0, status="completed")
    return row


def qualifies(row):
    return (row["finite"] is True and row["dual"] is True and
            all(0 <= row[f"{s}_{q}_rel"] < .01 for s in ("h","d") for q in CHANNELS) and
            all(0 <= row[q+"_delta_rel"] < 1. for q in CHANNELS))


def single_gate(rows):
    """Qualify on two consecutive post-update evaluations, no skipped checks."""
    if len(rows) < 2:
        return False
    a, b = rows[-2:]
    return (20 <= a["step"] and a["step"] % 20 == 0 and b["step"] == a["step"]+20
            and b["step"] <= 2000 and qualifies(a) and qualifies(b))


def _mean(values):
    values = list(values)
    return math.fsum(values)/len(values) if values else NA


def total_rel(rows, nparents=6):
    """De-duplicate the healthy state by ID; the three distinct damaged states carry equal weight."""
    groups = defaultdict(lambda: {"healthy":{}, "damaged":{}})
    for r in rows:
        group = groups[r["parent"]]
        for side, s in (("healthy","h"), ("damaged","d")):
            values = tuple(r[f"{s}_{q}_rel"] for q in CHANNELS)
            require(all(math.isfinite(x) and x >= 0 for x in values), "validation_nonfinite")
            require(group[side].setdefault(r[side],values)==values, "inconsistent_shared_reference")
    require(len(groups)==nparents>0, "validation_parent_count")
    values = {}
    for parent, table in sorted(groups.items()):
        h, d = table["healthy"], table["damaged"]
        require(len(h)==1 and len(d)==3 and not set(h).intersection(d), "validation_state_count")
        values[parent] = math.fsum(next(iter(h.values()))[k]+_mean(v[k] for v in d.values())
                                   for k in range(2))/4
    return _mean(values.values()), values


def choose(curve, planned=100):
    require(len(curve)==planned and set(curve)==set(range(1,planned+1)), "incomplete_selection")
    require(all(x is not None and x!=NA for x in curve.values()),"incomplete_selection")
    require(all(math.isfinite(x) and x>=0 for x in curve.values()), "selection_nonfinite")
    return min(curve, key=lambda n:(curve[n],n))


def pair_key(row):
    return (row["parent"],row["healthy"],row["damaged"])


def bind_denominators(plan, frozen):
    """Join the complete scoring roster, in the controller only. No flags go into training."""
    require(bool(plan) and len({p["role"] for p in plan})==1,"mixed_role_plan")
    role=plan[0]["role"]
    subset=[r for r in frozen if r["group"]=="core" and r["role"]==role]
    lookup={pair_key(r):r for r in subset}
    require(len(plan)==len({pair_key(p) for p in plan})==len(lookup)==len(subset)
            and set(lookup)=={pair_key(p) for p in plan},"denominator_roster")
    result=[]
    for p in plan:
        d=lookup[pair_key(p)]
        require(all(d[k]==p[k] for k in ("member_id","member_role","seat_id","scale")),
                "denominator_pair")
        item=dict(p)
        for flag in ("u_strong","N_strong","dual"):
            require(d[flag] in ("True","False"),"invalid_denominator_flag")
            item[flag]=d[flag]=="True"
        result.append(item)
    return result


def summarize(rows, plan, frozen=None):
    """Use the frozen roster for denominators, even when predictions are unavailable."""
    if frozen is not None:
        plan=bind_denominators(plan,frozen)
    key = pair_key
    seen = {key(r):r for r in rows}
    groups = defaultdict(list)
    require(len(seen)==len(rows) and set(seen)<={key(p) for p in plan}
            and len({key(p) for p in plan})==len(plan)>0, "summary_roster")
    totals = dict(planned=len(plan), completed=0, failed=0, missing=0)
    for p in plan:
        r = seen.get(key(p))
        status = "missing" if r is None else r["status"]
        require(status in ("completed","failed","missing"), "unknown_prediction_status")
        totals[status] += 1
        flags = {}
        for flag in ("u_strong","N_strong","dual"):
            require(flag in p or status=="completed","missing_frozen_denominators")
            flags[flag] = p[flag] if flag in p else r[flag]
            require(type(flags[flag]) is bool and (status!="completed" or r[flag] is flags[flag]),
                    "frozen_strength_mismatch")
        require(flags["dual"] == (flags["u_strong"] and flags["N_strong"]), "dual_strength_mismatch")
        groups[p["parent"]].append((flags,r if status=="completed" else None))
    totals["parents"] = len(groups)
    for q, flag, win in (("u","u_strong","u_win"),("N","N_strong","N_win"),("joint","dual","joint_win")):
        fractions = []
        strong, wins = 0, 0
        for group in groups.values():
            n = sum(flags[flag] for flags,_ in group)
            w = sum(int(r[win]) for flags,r in group if flags[flag] and r)
            if n:
                fractions.append(w/n)
            strong += n
            wins += w
        totals.update({q+"_strong":strong, q+"_weak":len(plan)-strong, q+"_wins":wins,
                       q+"_micro":wins/strong if strong else NA, q+"_macro":_mean(fractions),
                       q+"_undefined_parents":len(groups)-len(fractions)})
    for q in CHANNELS:
        for field, keep in ((q+"_delta_rel","strong"), (q+"_delta_abs","all"), (q+"_delta_abs","weak"),
                            ("h_"+q+"_rel","all"), ("d_"+q+"_rel","all")):
            means = []
            for group in groups.values():
                values = [r[field] for flags,r in group if r and
                          (keep=="all" or flags[q+"_strong"]==(keep=="strong"))]
                if values:
                    means.append(_mean(values))
            totals[field+"_"+keep+"_macro"] = _mean(means)
            totals[field+"_"+keep+"_undefined_parents"] = len(groups)-len(means)
    return totals


def score_summary(rows, plan, frozen=None):
    summary=summarize(rows,plan,frozen)
    if summary["completed"]!=summary["planned"]:
        return dict(total_rel_L2=NA,parent_total_rel_L2={},**summary)
    score,parents=total_rel(rows,summary["parents"])
    return dict(total_rel_L2=score,parent_total_rel_L2=parents,**summary)


def selectable(summary):
    require(summary["completed"]==summary["planned"]>0 and
            summary["failed"]==summary["missing"]==0 and summary["total_rel_L2"]!=NA,
            "incomplete_selection")
    return summary["total_rel_L2"]


def fixtures():
    rows = []
    def case(k, fixture, expected, actual, **extra):
        rows.append(dict(case_id="E-METRIC-"+k,fixture=fixture,expected=expected,actual=actual,**extra))
    good = dict(finite=True, dual=True, h_u_rel=.009, d_u_rel=.009, h_N_rel=.009, d_N_rel=.009,
                u_delta_rel=.999, N_delta_rel=.999)
    first, second = good|dict(step=20), good|dict(step=40)
    classify = lambda x:"pass" if single_gate(x) else "reject"
    case("TWO","连续两次低于所有硬界","pass",classify([first,second]))
    for name,bound in (("h_u_rel",.01),("d_u_rel",.01),("h_N_rel",.01),("d_N_rel",.01),
                       ("u_delta_rel",1.),("N_delta_rel",1.),("finite",False),("step",60)):
        case(name,"第 2 次检查 "+name+"="+str(bound),"reject",classify([first,second|{name:bound}]))
    case("ONLY","仅一个合格检查点","reject",classify([first]))
    def obs(x,n):
        return dict(u=[x],N=[n])
    unchanged = measure(obs(.1,0),obs(.1,0),obs(.1,0),obs(.1002,11))
    case("ZERO","100 mm 到 100.2 mm，预测不变","1.0 fail",
         str(unchanged["u_delta_rel"])+(" win" if unchanged["u_win"] else " fail"))
    flipped = measure(obs(0,0),obs(-.1,0),obs(0,0),obs(1.,0))
    case("SIGN","真值 +1，预测 -0.1","1.1",str(flipped["u_delta_rel"]))
    weak = measure(obs(0,0),obs(0,0),obs(0,0),obs(1e-6,10))
    weak.update(parent="g",healthy="h",damaged="d")
    case("EMPTY","两通道恰等绝对底限，分母为零",NA,
         summarize([weak],[weak])["joint_macro"])
    miss = unchanged|dict(parent="g",healthy="h",damaged="d")
    case("MISS","强对缺预测仍计入原分母","0.0",str(summarize([], [miss])["joint_macro"]))
    def val(h,d):
        return [dict(parent=f"g{p}",healthy="h",damaged=f"d{i}",h_u_rel=h,h_N_rel=h,
                     d_u_rel=d,d_N_rel=d) for p in range(6) for i in range(3)]
    a,b = val(0.,.10),val(.06,.06)
    va = total_rel(a)[0]
    vb = total_rel(b)[0]
    case("VAL","六父组，第一轮 0 与 0.1，第二轮全 0.06","0.05/0.06/1",
         f"{va:.12g}/{vb:.12g}/{choose({1:va,2:vb},2)}")
    dup = total_rel(a[::-1]+[a[0]])[0]
    case("DUP","倒序且重复引用同一健康行","unchanged","unchanged" if va==dup else "changed")
    case("TIE","并列时取较早轮","1",str(choose({2:vb,1:vb},2)))
    case("PREC","全精度选轮不先舍入","2",str(choose({1:np.nextafter(vb,1.),2:vb},2)))
    for k,fn,reason in (("PARTIAL",lambda:choose({1:va},2),"incomplete_selection"),
                        ("PARENT",lambda:total_rel(a[3:]),"validation_parent_count"),
                        ("BADVAL",lambda:total_rel(a+[a[0]|dict(h_u_rel=.3)]),"inconsistent_shared_reference")):
        try:
            fn()
            actual = "escaped"
        except ValueError as exc:
            actual = str(exc)
        case(k, "选轮拒收 "+k,reason,actual)
    return rows
