"""Pre-registration uses only frozen 03 selection data, with design keys from 02."""
from pathlib import Path
import sys,datetime,hashlib
O=Path(__file__).resolve().parent
S=O.parent/"03";B2=O.parent/"02"
sys.path.insert(0,str(S))
from ops import rows,sha,read,need,np,table,dump,combos,TAU,FLOOR
from aggregate import boot
def freeze():
    need(not (O/"lock.json").exists(),"locked")
    need(not (O/"predictions").exists() and not (O/"score").exists(),"prior run")
    cfg=read(S/"plan.json")
    need(cfg["schedule"]==51 and cfg["primary"].startswith("0bP"),"curve")
    runs=rows(S/"training.csv")
    data=rows(S/"parents.csv");result=[]
    for stage in ("common","best"):
        for region in ("ID","S4","S5"):
            hist=[]
            for seed in (11,29,47):
                a,b=[{v["tag"]:float(v["E"]) for v in data if v["stage"]==stage and v["region"]==region
                      and v["output"]=="model" and v["id"]==f"0bP_{n}_{seed}"} for n in (100,130)]
                need(a.keys()==b.keys() and len(a)==(18 if region=="ID" else 6),"coverage")
                tags=list(a);ix=boot(tags);A=np.array(list(a.values()));Z=np.array([b[t] for t in tags])
                dist=1-Z[ix].mean(1)/np.maximum(1.e-12,A[ix].mean(1));g=1-Z.mean()/A.mean()
                hist.append((g,dist));lo,hi=np.quantile(dist,[.025,.975])
                result.append(dict(stage=stage,region=region,seed=seed,parents=len(tags),E100=A.mean(),E130=Z.mean(),g=g,lo=lo,hi=hi))
            lo,hi=np.quantile(np.median([z for _,z in hist],0),[.025,.975])
            result.append(dict(stage=stage,region=region,seed="median",parents=len(tags),
              positive=sum(int(g>0) for g,_ in hist),g=np.median([g for g,_ in hist]),lo=lo,hi=hi))
    for r in result:
        z,=[v for v in rows(S/"curves.csv") if v["arm"]=="0bP" and (v["domain"],v["stage"],v["seed"])==(r["region"],r["stage"],str(r["seed"]))]
        need(all(abs(float(z[k])-r[k])<1.e-12 for k in ("g","lo","hi")),"03 paired")
    table(O/"decision.csv",result)
    flags=[r["id"] for r in runs if r["id"].startswith(("0bP_100_","0bP_130_")) and r["truncated"]=="True"]
    need(all(r["g"]<.05 for r in result if r["region"]=="ID" and r["seed"]=="median") and flags,"review expansion")
    selection={r["id"]:dict(best=int(r["beststep"]),last=int(r["step"]),sha=r["weights_sha"],order=r["order"]) for r in runs
               if r["size"] in ("130","small87","mixed87")}
    need(len(selection)==24,"weights")
    for rid,s in selection.items():need(s["sha"]==sha(S/"runs"/rid/"weights.npz"),rid)
    design=read(B2/"roster.json");test=[r["seat_id"] for r in rows(B2/"parents.csv") if r["role"]=="test"]
    etags=[t for t in design["region"] if t in test]
    fd={t:[r["member_id"] for r in rows(B2/"damage_plan.csv") if r["tag"]==t] for t in etags}
    need(len(test)==40 and len(etags)==15 and sum(map(len,fd.values()))==45,"test roster")
    plan=dict(locked=datetime.datetime.now().astimezone().isoformat(),source03=sha(S/"seal.json"),source02=sha(B2/"seal.json"),
            plan03=sha(S/"plan.json"),decision=sha(O/"decision.csv"),training_censored=flags,
            expansion=False,counts=[130,30,40],reason="Both median gains below 5%, best 1/3 positive, truncated fits. No test signal used.",
            selection=selection,mask="u free, N all tension positive, R fixed with -Fc",inputs="only x, known candidate EA/L, full applied forces; input-only constants fixed by ops.py",
            code03={p:sha(S/p) for p in ("ops.py","metrics.py","pcg.py","train.py","directions.py")},
            methods="all six 130 x3; same-u recovery 0aP; two 87 B; LU; Classic and 0bP Arm2 x3 T20 + tol 1e-6",
            snapshots="2nd optimizer update replay, second validation 200, best and final; deduplicate by step; best only for score",
            test=test,C=design["conditional"],E=etags,fd=fd,seed=2404,combos=combos(),floors=FLOOR,signal=TAU,
            E_plan="C06, one member at a time, M/G at 0 and .10; derivative of converged equation attributed to LU; 20-step PCG differentiated; B ablations only for B",
            fd_steps=[.001,.0005],near_zero="pred norm <= 1e-10 max(truth,tau/.1) or truth norm <= 1e-10 tau/.1",
            bootstrap="2000 paired resamples, parent clusters within family x scale; singletons in E use family strata aggregated across scales",
            invalid="retain denominators; failed solver pair cannot win; report errors on finite subset; mismatch or interruption blocks scoring",
            timing=dict(tags=[f"dev_F1_S{i}_01" for i in range(2,6)],loads=[1,30],mapdl=3,others=20,seed=11,pcg_tol=1.e-6))
    dump(O/"lock.json",plan)
    print(plan["locked"],plan["training_censored"],sha(O/"lock.json"))
    for r in result:
        if r["seed"]=="median":print(r)
if __name__=="__main__":freeze()
