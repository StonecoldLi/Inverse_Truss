"""Validate the frozen experimental units before computing any table."""
from exam import L,O,Q,H,groups,roster,bench_key,need,rows,load,digest,residual_match,np


def expected(tag):
    """One response per (parent, state, actual method/seed, load)."""
    need(tag in L["test"] or tag in L["C"] or tag.startswith("dev_"),"unknown parent "+tag)
    result={}
    for s,keys in groups(tag).items():
        for ident in roster(tag,s)[1]:
            m=bench_key(ident)
            method,seed=("LU","0") if m=="LU" else m.rsplit("_",1)
            for k in keys:
                if tag in L["C"]:panel="C"
                elif s!="H":panel="E"
                elif k in H[8:]:panel="A"
                elif k=="H__ood_direct__point_Z":panel="D"
                else:panel="anchor"
                idx=(s,m,k)
                need(idx not in result,"duplicate design key")
                result[idx]=(method,seed,panel)
    return result


def validate_cases(tag,records):
    remaining=expected(tag)
    _,family,scale,_=tag.split("_")
    eligible={}
    for row in records:
        s,m,k=row["state"],row["model"],row["key"]
        idx=(s,m,k)
        need((row["tag"],row["family"],row["scale"])==(tag,family,scale),"parent mismatch")
        need(idx in remaining,f"unexpected or duplicate case {tag} {idx}")
        need((row["method"],str(row["seed"]),row["group"])==remaining.pop(idx),
             f"method, seed or group mismatch {tag} {idx}")
        need(str(row["valid"]) in ("0","1"),"invalid status")
        ok=bool(int(row["valid"]))
        if ok:
            need(np.isfinite(float(row["E"])),"nonfinite score")
            if "_eps6_" in m:
                stored,measured=float(row["residual"]),float(row["equil"])
                need(stored<=1.e-6 and residual_match(stored,measured),f"unflagged residual mismatch {tag} {idx}")
        else:
            need(not any(int(row[f+q]) for q in Q for f in ("pass2_","pass99_")),"failed case counted as success")
        eligible[m,k]=ok
    if remaining:
        raise ValueError(f"missing case {tag} {next(iter(remaining))}, missing total {len(remaining)}")
    return eligible


def validate_pairs(tag,records,eligible):
    remaining={(m,k,q) for m,k in eligible if k.split("__")[0]!="H" and tag not in L["C"] for q in Q}
    _,family,scale,_=tag.split("_")
    for row in records:
        m,k,q=row["model"],row["key"],row["q"]
        idx=(m,k,q)
        need(idx in remaining,f"unexpected or duplicate increment {tag} {idx}")
        remaining.remove(idx)
        state,tail=k.split("__",1)
        need((row["tag"],row["family"],row["scale"],row["mechanism"],row["case"])==
             (tag,family,scale,state.split("_")[-1][0],tail.split("__")[-1]),"increment key mismatch")
        ok=eligible[m,k] and eligible[m,"H__"+tail]
        den=float(row["norm_true"])
        strong=den>float(row["tau"])
        win=ok and strong and float(row["absolute"])<den
        need((int(row["eligible"]),int(row["strong"]),int(row["win"]))==(ok,strong,win),
             f"inconsistent increment {tag} {idx}")
    if remaining:raise ValueError(f"missing increment {tag} {next(iter(remaining))}")


def parent_records(tag):
    """Use the committed scores only. The file hashes also cover all non-key fields."""
    receipt=f"score/{tag}.json"
    need(digest(receipt)==load("complete.json")["tags"][tag],"parent receipt "+tag)
    data=rows(O/"cases"/(tag+".csv"))
    pairs=rows(O/"pairs"/(tag+".csv")) if tag in L["test"] else []
    validate_pairs(tag,pairs,validate_cases(tag,data))
    files=load(receipt)["files"]
    required={f"cases/{tag}.csv"}
    if tag in L["test"]:required.add(f"pairs/{tag}.csv")
    need(set(files)==required and all(digest(f)==files[f] for f in required),"changed scores "+tag)
    return data,pairs
