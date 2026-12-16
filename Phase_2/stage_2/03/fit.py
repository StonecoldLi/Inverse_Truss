"""Execute the preregistered 03 training waves. Keep completed runs when resuming."""
from ops import *
import subprocess
from concurrent.futures import ThreadPoolExecutor
def worker(job):
    seed,phase=job
    with make(f"logs/phase{phase}_{seed}.txt").open("a",encoding="utf8") as f:
        subprocess.run([sys.executable,"-B","-u","train.py",str(seed),str(phase)],cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
def fit():
    plan=read("plan.json");times=[]
    for phase in [0,1]:
        if all((R/"runs"/j["id"]/"done.json").exists() for j in plan["jobs"] if j["arm"][0]==str(phase)):continue
        start=now()
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(worker,[(s,phase) for s in (11,29,47)]))
        times.append(dict(phase=phase,wall_s=now()-start))
        print("finished",times[-1],flush=True)
        with make("logs/wall.jsonl").open("a") as f:f.write(json.dumps(times[-1])+"\n")
    results=[read("runs/"+j["id"]+"/done.json") for j in plan["jobs"]]
    need(len(results)==len({j["id"] for j in results})==48 and all(r["plan"]==sha("plan.json") for r in results),"roster")
    table("training.csv",results)
    print("common",min(r["step"] for r in results),"truncated",sum(r["truncated"] for r in results))
if __name__=="__main__":fit()
