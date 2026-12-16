from allbars import *
import subprocess,traceback,datetime
from concurrent.futures import ProcessPoolExecutor,as_completed
def stamp():return datetime.datetime.now().astimezone().isoformat()
def run():
    lockcheck()
    if (O/"predictions.json").exists():
        print("reusing predictions");return
    need(not (O/"scoring.json").exists(),"scoring already started")
    reg=dict(lock=digest("lock.json"),code={p:digest(p) for p in ("exam.py","freeze.py","bridge.py","derivative_checks.py","allbars.py","second.npz","dev/guards.json","dev/directions.json")})
    if (O/"preregistered.json").exists():need(load("preregistered.json")["registration"]==reg,"drift")
    else:
        need(not any("final_score" in s for s in (B2/"access.jsonl").read_text().splitlines()),"prior test access")
        save("preregistered.json",dict(registration=reg,lock=digest("lock.json"),time=stamp()))
    start=now()
    subprocess.run([sys.executable,"-B",str(O/"bridge.py"),"inputs"],check=True)
    tags=L["test"]+L["C"]
    # Preflight every input schema before running the sealed queue.
    collected={}
    for t in tags:
        x=unpack("inputs/"+t+".npz")
        collected[t]=digest("inputs/"+t+".npz")
        for s,keys in groups(t).items():
            a,k=candidate(x,s);F=loads(x,keys);need(F.shape==(len(keys),a["xyz_m"].size),t)
        if t in L["E"]:need(set(L["fd"][t])<=set(x["member_ids"]),t)
    save("input_hashes.json",collected)
    print("inputs ready",len(tags),flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(produce_E,t) for t in sorted(L["E"],key=lambda t:t.split("_")[2],reverse=True)]
        jobs.extend(pool.submit(prod,t) for t in tags)
        for i,j in enumerate(as_completed(jobs)):print(i,j.result(),round(now()-start,1),flush=True)
    receipts={}
    for t in tags:
        p=load("logs/predict/"+t+".json")
        need(len(p["files"])==len(groups(t)),t)
        receipts[t]={}
        for rel in p["files"]:
            r=load(Path(rel).with_suffix(".json"));need(r["input"]==collected[t] and r["lock"]==reg["lock"],t)
            receipts[t][rel]=r["sha256"]
        if t in L["E"]:
            p=f"directions/{t}/manifest.json";cert=load(p)
            need(cert["input"]==collected[t] and cert["lock"]==reg["lock"] and len(cert["files"])==93,t)
            receipts[t][p]=digest(p)
    need(not any('"_y.npz' in s or '_y.npz.dpapi' in s for s in (B2/"access.jsonl").read_text().splitlines() if "final_score" in s),"label access")
    save("predictions.json",dict(lock=reg["lock"],inputs=digest("input_hashes.json"),time=stamp(),tags=receipts,wall=now()-start))
    print("committed",digest("predictions.json"),flush=True)
if __name__=="__main__":
    try:run()
    except Exception:
        file("failures/blind_"+str(time.time_ns())+".txt").write_text(traceback.format_exc(),encoding="utf8");raise
