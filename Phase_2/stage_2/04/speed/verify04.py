"""Read-only coverage and timing checks for speed04.py."""
from speed04 import D,TAGS,CPU,GPU,WEIGHT,REPS,PARTS,HD,H,rows,np,need,sha,read
from collections import defaultdict
import json

def check():
    timing=rows(D/"timing.csv")
    accuracy=rows(D/"accuracy.csv")
    summary=rows(D/"summary.csv")
    def key(r):return r["tag"],int(r["n"]),r["method"],r["cached"]
    groups={(t,n,m,c) for t in TAGS for n in (1,30) for m in (CPU+GPU) for c in ("True","False")}
    need(len(groups)==len(summary)==80 and groups==set(map(key,summary)),"summary keys")
    details=defaultdict(list)
    for r in timing:details[key(r)].append(r)
    slots=defaultdict(list)
    for r in accuracy:slots[key(r)].append(r)
    need(len(timing)==1680 and groups==set(details),"time cells")
    need(len(accuracy)==sum(k[1] for k in groups) and groups==set(slots),"accuracy cells")
    for m in (CPU+GPU):
        run=read(D/"runs"/m/"runtime.json")
        need(run["script_sha"]==sha(D/"speed04.py") and run["threads"]==1 and run["reps"]==20,"worker provenance")
        if m in WEIGHT:need(run["weights_sha"]==sha("runs/"+WEIGHT[m]+"/weights.npz"),"checkpoint")
    for s in summary:
        k=key(s);tag,n,m,c=k
        g=details[k];a=slots[k]
        need(len(g)==21 and set(int(r["rep"]) for r in g)==set(range(-1,REPS)),"timing "+str(k))
        need(len(a)==n and {r["slot"] for r in a}==set([HD] if n==1 else H[8:]),"accuracy "+str(k))
        need(int(s["reps"])==REPS and int(s["total_rhs"])==REPS*n,"count")
        for r in g:
            dt=float(r["forward"]);fb=float(r["forward_backward"])
            need(np.isfinite([dt,fb]).all() and dt>0 and fb>float(r["reverse"])>0,"time")
            need(dt+1.e-10>=sum(float(r[q]) for q in PARTS),"time decomposition")
            if c=="True":need(all(float(r[q])==0 for q in ("assembly","factor","graph","structure_transfer")),"cache")
        trial=[r for r in g if r["rep"]!="-1"]
        need(np.isclose(sum(float(r["forward"]) for r in trial)*1000/REPS,float(s["total_ms"]),rtol=1.e-12),"mean")
        need(sum(int(r["failure_rhs"]) for r in trial)==int(s["failed_rhs"]),"failed")
        need(sum(int(r["adjoint_failure_rhs"]) for r in trial)==int(s["adjoint_failed_rhs"]),"adjoint failed")
        rec,=[r for r in trial if r["rep"]=="0"]
        for q in ("u_rel","N_rel","R_rel"):
            need(np.isclose(np.mean([float(i[q]) for i in a]),float(rec[q]),rtol=1e-12),"accuracy binding")
        if m in GPU:
            need(max(float(r[q]) for q in ("max_compare","max_vjp_compare") for r in g)<=1e-10,"GPU parity")
        if m=="LU":need(max(float(r["max_response"]) for r in g)<1.e-10,"LU")
        if m in ("Classic","Arm2") and int(s["failed_rhs"])==0:
            need(max(float(r["max_residual"]) for r in trial)<=1.e-6+1.e-10,"PCG")
    return dict(groups=len(groups),measured_calls=len(groups)*REPS,warmup_calls=len(groups),
         measured_rhs=sum(int(s["total_rhs"]) for s in summary),accuracy_slots=len(accuracy),
         iterative_rhs=sum(int(s["total_rhs"]) for s in summary if s["method"] in ("Classic","Arm2")),
         failed=sum(int(s["failed_rhs"]) for s in summary),adjoint_failed=sum(int(s["adjoint_failed_rhs"]) for s in summary),
         GPU_max_rel=max(float(r["max_compare"]) for r in timing if r["method"] in GPU),
         GPU_vjp_max_rel=max(float(r["max_vjp_compare"]) for r in timing if r["method"] in GPU),
         LU_max_rel=max(float(r["max_response"]) for r in timing if r["method"]=="LU"))
if __name__=="__main__":print(json.dumps(check(),indent=2))
