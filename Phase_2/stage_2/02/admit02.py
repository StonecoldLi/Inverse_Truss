"""Commit the first eligible draw per slot, then assign entire closure components."""
from batch02 import *
from design02 import freeze, candidate, draws
from geometry02 import screen
from concurrent.futures import ProcessPoolExecutor

def trial(s):
    path=f"attempts/{s['seat_id']}_k{s['attempt']:02d}"
    if (ROOT/(path+"_result.json")).exists():
        r=read(path+"_result.json")
        need(all(r[k]==v for k,v in s.items()) and sha(r["path"])==r["sha256"] and
             read(r["path"])["l0"]["generator_code_sha256"]==sha("geometry02.py"),"resume_input")
        return r
    try: return screen(s)
    except Exception:
        save(path+"_interrupted.json",dict(parameters=s,traceback=traceback.format_exc()))
        raise

def historical():
    lib=P/"runs/1.2"
    old=lib/"p2_0/20261214T215458_10c9e08f/schema/legacy_records.json"
    for i,r in enumerate(read(old)):
        yield "legacy"+str(i),r,old
    for f in ("F1","C1","C2"):
        path=lib/f"p2_1a/20261213T225951_96890d9b/cards/{f}/geometry.json"
        yield "card"+f,read(path),path
    base=lib/"p2_1b/20261214T235423_e9ba3dd7"
    for row in csvrows(base/"pilot_manifest.csv"):
        path=base/row["geometry_path"]
        need(sha(path).upper()==row["geometry_sha256"],"pilot_input")
        yield "pilot"+row["seat_id"],read(path),path

class Registry:
    def __init__(self):
        self.objects=[]
        self.indices=[]
        self.pairs=[]
        self.ledger=[]
        self.admitted={}
        src=[]
        for tag,r,path in historical():
            obj=shape(r,tag)
            need(dedup.canonical_fingerprint(obj)==r["l1"]["canonical_fingerprint"],"upstream_fingerprint")
            self.add(obj,True)
            src.append(dict(id=tag,source=path.relative_to(P).as_posix(),sha256=sha(path),
                         project=obj.project,parent=obj.parent,geometry_id=r["l1"]["geometry_id"]))
        groups,q=dedup.close_groups(self.objects,self.pairs)
        need(len(src)==45 and len(set(groups.values()))==40 and not q,"upstream")
        table("sources.csv",src)

    def add(self,obj,history=False):
        idx=dedup.shape_index(obj)
        pairs=[dedup.compare(a,obj,shapes=(old,idx)) for a,old in zip(self.objects,self.indices)]
        failures=[p for p in pairs if p["decision"]!="distinct"]
        if failures and not history: return failures
        self.objects.append(obj)
        self.indices.append(idx)
        self.pairs.extend(pairs)
        return []

    def accept(self,item,row):
        tag=item["seat_id"]
        for k in range(1,21):
            s=candidate(item,k)
            if k>1: row=trial(s)
            r=read(row["path"])
            reasons=list(row["errors"])
            if not reasons:
                conflict=self.add(shape(r,tag))
                if conflict:
                    save(f"attempts/{tag}_k{k:02d}_conflicts.json.gz",conflict)
                    reasons+=["closure_"+p["decision"] for p in conflict]
            row.update(accepted=not reasons,primary_reason=reasons[0] if reasons else "accepted",errors=reasons)
            self.ledger.append(row)
            if not reasons:
                out=ROOT/"geometries"/(tag+".json.gz")
                out.parent.mkdir(exist_ok=True)
                if not out.exists(): os.link(ROOT/row["path"],out)
                need(sha(out)==row["sha256"],"archive_drift")
                self.admitted[tag]=dict(seat=s,sha256=row["sha256"],geometry_id=row["geometry_id"],
                    project_id=row["project_id"],parent_design_id=row["parent_design_id"])
                return
            table("rejection_ledger.csv",self.ledger)
            if any(code not in ("closure_merge","closure_isolate","tube_clearance_violation","insufficient_pyramid_depth")
                   for code in reasons):
                raise ValueError("non_retryable:"+tag+":"+str(reasons))
        raise ValueError("seat_exhausted:"+tag)
    def commit(self):
        g,q=dedup.close_groups(self.objects,self.pairs)
        need(not q and len(set(g.values()))==40+len(self.admitted),"cross_closure")
        save("closure.json.gz",dict(components=g,quarantined=list(q),pairs=self.pairs))
        table("rejection_ledger.csv",self.ledger)
        print("closure",len(g),len(set(g.values())),len(self.pairs),len(q),flush=True)
        return g

def main():
    start=prof()
    freeze()
    roster=read("roster.json")
    seats=read("seats.json")
    reserve=read("phase3_seats.json")
    reg=Registry()
    probe=[next(s for s in seats if s["role"]=="dev" and s["scale"]==f"S{k}") for k in range(1,6)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for group in [reserve,probe,[s for s in seats if s not in probe]]:
            work=pool.map(trial,[candidate(s,1) for s in group])
            for item,row in zip(group,work,strict=True):
                reg.accept(item,row)
                if len(reg.admitted)%10==0:print("accepted",len(reg.admitted),elapsed(start),flush=True)
            groups=reg.commit()
            if group==reserve:
                lock("phase3_lock.json",{k:dict(v,closure=groups[k]) for k,v in reg.admitted.items()})
            if group==probe:
                table("geometry_probe.csv",[r for r in reg.ledger if r["seat_id"] in
                      {i["seat_id"] for i in probe} and r["accepted"]])
    selected={}
    summary=[]
    for item in seats:
        tag=item["seat_id"]
        v=reg.admitted[tag]
        r=geom(tag)
        s=v["seat"]
        selected[tag]=dict(**v,parent=groups[tag],**draws(s,r,roster))
        rank=roster["train_order"].index(tag)+1 if s["role"]=="train" else None
        t=selected[tag]
        p=r["l1"]["surface"]["parameters"]
        summary.append(dict(**s,parent=groups[tag],geometry_id=v["geometry_id"],project_id=v["project_id"],
            parent_design_id=v["parent_design_id"],nodes=len(r["l1"]["node_ids"]),bars=len(r["l1"]["members"]),
            Lx_m=p["Lx_m"],Ly_m=p["Ly_m"],rise_m=p["rise_m"],depth_m=p["vertical_depth_m"],
            geometry_sha=v["sha256"],geometry_path=f"geometries/{tag}.json.gz",
            rank=rank,apdl=t["apdl"],region=t["region"],table_C=t["conditional"],table_D=t["table_D"],
            small_ablation=s["role"] in ("train","dev") and s["scale"] in ("S1","S2")))
    need(len(selected)==200 and len(set(t["parent"] for t in selected.values()))==200,"parent_count")
    lock("admitted.json",selected)
    table("parents.csv",summary)
    table("damage_plan.csv",[dict(tag=k,**member) for k,v in selected.items() for member in v["single"]])
    overlap=[]
    for left,right in itertools.combinations(["train","dev","test"],2):
        def dims(role): return Counter((r["m"],r["n"]) for r in summary if r["role"]==role)
        a,b=dims(left),dims(right)
        overlap.append(dict(left=left,right=right,grid_templates_left=len(a),grid_templates_right=len(b),
            common_grids=len(a.keys()&b.keys()),same_grid_and_connectivity_pairs=sum(a[x]*b[x] for x in a),
            total_pairs=sum(a.values())*sum(b.values()),same_closure=0))
    table("template_overlap.csv",overlap)
    save("geometry_summary.json",dict(**elapsed(start),reserve=30,formal=len(selected),attempts=len(reg.ledger),
         rejected=sum(not r["accepted"] for r in reg.ledger),pairs=len(reg.pairs),
         source_sha={f:sha(f) for f in ("rules.json","seats.json","phase3_lock.json","roster.json","admitted.json",
         "closure.json.gz","geometry02.py","design02.py","admit02.py")}))
if __name__=="__main__": main()
