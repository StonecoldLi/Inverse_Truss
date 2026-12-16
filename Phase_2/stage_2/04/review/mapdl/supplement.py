"""Register the 04 review inputs before solving. Only main_x of 3 development parents is opened."""
import sys
from pathlib import Path
from unittest.mock import patch
HERE = Path(__file__).resolve().parent
JOBS = HERE / "jobs"
sys.path.insert(0, str(HERE.parents[1]/"mapdl"))
import cold  # registers 02.learning.reader.guard(), including a block on sealed and audit
from batch02 import B, fe, np, read, save, sha, need, rng, rel, dumps, time, traceback, csvrows
from design02 import schedule, candidate, draws
from geometry02 import generate
from states02 import new_load, support_variant
from Phase_2.src.p2_apdl import apdl, runner, records
import design02, states02, geometry02

# 04_Reviews/2.md: first development parent in each empty cell.
POINTS = {"dev_C1_S3_01":"54", "dev_C2_S1_01":"46", "dev_C2_S4_01":"169"}
EXTRA = "188"
PLAN = HERE/"plan.json"
LIMITS = dict(cross_L2=1.e-6, floors_SI=records.FLOOR, physics=1.e-10, actual_F=1.e-10,
    near_zero="abs(MAPDL component) < 0.001 * channel peak, all if peak=0; absolute L2 and max",
    projection_min_both=.30, direct_vs_reconstructed=1.e-12)
def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")

def groups():
    dev = cold.Library("dev")
    for item in schedule("dev"):
        t=item["seat_id"]
        if t not in POINTS:
            continue
        need(t == min(k for k in dev.tags if k[:-2]==t[:-2]),"development order")
        s=candidate(item,1)
        r=generate(s)
        h=fe.build(r,s)
        x=dev.inputs(t)
        ref,forces=cold.model(x,1)
        need(all(np.array_equal(v,h[k]) for k,v in ref.items()),"development model mismatch")
        need(all(np.array_equal(x["H__basis__"+k+"_F"].ravel(),h["forces"][k]) for k in B),"basis")
        base=sum(records.components(h).values())
        need(np.array_equal(forces["C06"],base),"C06 mismatch")
        draw=draws(s,r,dict(region=[],conditional=[t],apdl=[]))
        pt=draw["independent_node"]
        need(pt==POINTS[t] and 3*h["node_ids"].index(pt)+2 in h["free"],"point mismatch")
        point,projection=new_load(h,pt)
        yield "H",s,r,h,h,{"C06":base,"point_Z":point},projection
        if t=="dev_C1_S3_01":
            need(draw["support_node"]==EXTRA and pt!=EXTRA,"support mismatch")
            rs,ms=support_variant(h,r,s,EXTRA)
            yield "support",s,rs,ms,h,{"C06":base},None
            for code,scale in [("rise095",.95),("rise105",1.05)]:
                sv=dict(s,f_ratio=s["f_ratio"]*scale)
                rv=generate(sv)
                mv=fe.build(rv,sv)
                need(rv["l1"]["members"]==r["l1"]["members"] and
                     rv["l0"]["parent_design_id"]==r["l0"]["parent_design_id"] and
                     all(np.array_equal(mv[k],h[k]) for k in ("free","fixed","node_ids","E","A","rho")),"rise")
                follow=sum(records.components(mv).values())
                need(rel(follow,base)>1.e-8,"coincident loads")
                yield code,sv,rv,mv,h,{"follow_C06":follow,"fixed_C06":base},None

def inputs():
    dev = cold.Library("dev")
    alljobs=[]
    for i,(code,s,r,m,h,F,z) in enumerate(groups(),1):
        t=s["seat_id"]
        job=dict(tag=t,variant=code,mode="H",slot="d02",run=f"j{i:02d}")
        payload=cold.deck(m,F)
        need(b"ACEL," not in payload[0].upper(),"acceleration present")
        info=dict(job=job,geometry_id=r["l1"]["geometry_id"],source_main_x=dev.items[t]["inputs_sha"],
                  f_ratio=s["f_ratio"],nodes=len(m["xyz"]),bars=len(m["edges"]),
                  extra_Z_node=EXTRA if code=="support" else None,point_Z=z,
                  fixed_dofs_0_based=m["fixed"],force_sha256={k:apdl._sig(f) for k,f in F.items()},
                  deck_sha256=payload[1]["deck_sha256"])
        alljobs.append((info,s,r,m,h,F,payload))
    need(len(alljobs)==6 and sum(len(row[5]) for row in alljobs)==11,"incomplete roster")
    return alljobs

def bind(m,F,payload):
    def adapter(model,loads,components,modes,job):
        need(model is m and loads is F and not components and modes==0 and job=="d02","payload mismatch")
        return payload
    return patch.object(apdl,"_payload",adapter)

def register(mode):
    jobs=inputs()
    modules=(cold,cold.engine,apdl,runner,records,design02,geometry02,states02,fe,fe.load_rules)
    reg=dict(purpose="04 supplemental static checks only, regenerated development inputs, no label access",
        limits=LIMITS,choice="02 design02.draws condition stream, seed 2402. Nodes [0] support, [1] point.",
        force="C06 D+0.75 Lr+0.45 W+X. Explicit gravity exactly once. Point only -1000 N. Fixed uses baseline C06.",
        jobs=[row[0] for row in jobs],code=sha(Path(__file__)),
        upstream={mod.__name__:sha(Path(mod.__file__)) for mod in modules})
    if mode=="plan":
        need(not PLAN.exists() and not JOBS.exists(),"plan already exists")
        save(PLAN,dict(data=reg,executable=runner.initialize(),frozen_local=now()))
    frozen=read(PLAN)
    need(dumps(reg)==dumps(frozen["data"]),"input or code drift")
    if mode=="run":
        need(runner.initialize()==frozen["executable"],"MAPDL drift")
    return jobs

def run(mode):
    need(mode in ("plan","run"),"expected plan or run")
    jobs=register(mode)
    print("Plan",sha(PLAN),flush=True)
    failed=[]
    for info,s,r,m,h,F,payload in jobs:
        j=info["job"]
        folder=JOBS/j["run"]
        print(j,list(F),info["deck_sha256"][:12],flush=True)
        if mode=="plan":
            continue
        try:
            need(not folder.exists() or (folder/"launch.json").exists(),"retained incomplete job")
            with patch.object(cold.engine,"CROSS",JOBS), bind(m,F,payload):
                launch=cold.engine.run_job(folder,j,m,F,{},0)
                need(launch["deck_sha256"]==info["deck_sha256"],"deck")
                out,audit=apdl.read_job(folder,m,F,{},0,j["slot"])
                print("read",launch["seconds"],audit["warnings"],audit["errors"],flush=True)
        except Exception:
            e=dict(job=j,traceback=traceback.format_exc(),timestamp=now())
            save(HERE/"failures"/(j["run"]+"_"+str(time.time_ns())+".json"),e)
            failed.append(e)
            print(e["traceback"],flush=True)
            if not (folder/"launch.json").exists():
                raise
    need(not failed,"incomplete readbacks")
if __name__=="__main__":
    run(sys.argv[1])
