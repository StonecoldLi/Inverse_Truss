"""One parent at a time. One primary nominal model and isolated controls, no model fitting."""
from states02 import *
from vault02 import write_arrays
from geometry02 import generate, inspect
from concurrent.futures import ProcessPoolExecutor
import argparse

def state_key(config,ids,d,mode):
    damage=[dict(member_id=i,mechanism="axial_modulus_loss" if mode=="M" else "axial_area_loss",d=float(d))
            for i in ids]
    weight="coupled_self_weight" if mode=="G" else "fixed_load"
    return schema.state_fingerprint(config,damage,weight)

def check_pair(m,a,b,kind,case):
    rows=records.compare(m,a,b,kind,case,1e-12)
    need(all(r["passed"] for r in rows),"pair:"+str(rows))
    return rows

def nominal_arrays(m):
    return dict(xyz_m=m["xyz"],connectivity=m["edges"],node_ids=np.array(m["node_ids"]),
        member_ids=np.array(m["member_ids"]),member_role=np.array(m["roles"]),fixed=m["fixed"],free=m["free"],
        area_m2=m["A0"],E_Pa=m["E0"],density_kg_m3=m["rho"],length_m=m["L"],nu=m["nu"],
        outer_diameter_m=m["outer_diameter_m"],wall_m=m["wall_m"],ball_mass_kg=m["ball_mass"],
        other_mass_kg=m["other_mass"],gravity_m_s2=np.array([0.,0.,-9.81]))

class Producer:
    def __init__(self,tag,v):
        self.tag=tag
        self.v=v
        self.s=v["seat"]
        self.role=self.s["role"]
        self.r=geom(tag)
        need(sha(f"geometries/{tag}.json.gz")==v["sha256"],"geometry_sha")
        self.config=plan.nominal(self.r)["mech_config_id"]
        self.h=fe.build(self.r,self.s)
        self.archive=defaultdict(dict)
        self.out=dict(tag=tag,role=self.role,states=[],responses=[],mechanism=[],files={},controls=[],variants={})
        self.out["config"]=self.config
        self.out["load_balance"]=self.h["load_balance"]
        self.out["wind"]=windcheck(self.h)
        self.out["physical"]=self.h["checks"]
        self.loads={}
        self.health={}

    def state(self,code,m,ids=(),d=0.,mode="H",scope="main",variant=None,group="healthy"):
        gid,cfg,h=self.v["geometry_id"],self.config,self.h
        if variant is not None:gid,cfg,h=variant
        key=state_key(cfg,ids,d,mode)
        label=dict(state=code,scope=scope,group=group,geometry_id=gid,mech_config_id=cfg,state_id=key,mode=mode,
                   members=list(ids),d=d,**verify_state(m,h,ids,d,mode))
        self.out["states"].append(label)
        prefix=code+"__"
        for k in ("E","A","mass","Aweight"):
            self.archive[scope+"_x"][prefix+k]=m[k]
        return label

    def add(self,st,m,case,kind,F,y,scope=None,alpha=None):
        scope=scope or st["scope"]
        loc=st["state"]+"__"+kind+"__"+case
        need(loc+"_F" not in self.archive[scope+"_x"],"duplicate_key:"+loc)
        test=fe.check(m,F,y)
        need(test["passed"],f"{self.tag}:{loc}:{test}")
        del test["symmetry"]
        s=subsets(m,y)
        self.archive[scope+"_x"][loc+"_F"]=F.reshape(-1,3)
        for q in Q:self.archive[scope+"_y"][loc+"_"+q]=s[q]
        row=dict(state=st["state"],state_id=st["state_id"],scope=scope,case_type=kind,case=case,solver="Python_FP64",
                 source="superposition" if kind=="reconstructed_combo" else "direct",alpha=alpha,slot=loc,
                 **fp(m,F),**test)
        self.out["responses"].append(row)

    def healthy(self):
        m=self.h
        out=self.out
        st=self.state("H",m)
        self.archive["main_x"].update(nominal_arrays(m))
        for a,parts in m["parts"].items():
            for name,v in parts.items():self.archive["main_x"]["part__"+a+"__"+name]=v.reshape(-1,3)
        F=self.loads=all_loads(m)
        C=combos()
        A=np.column_stack([F[b] for b in B])
        combinations={k:A@c for k,c in C.items()}
        out["uniqueness"]=unique(combinations,m)
        # Each basis is solved in the healthy state. C06 is a separate factorization from component loads.
        Y=self.health=fe.solve(m,{b:F[b] for b in B})
        Y.update(fe.solve(m,{"C06":F["C06"]}))
        for b in B:self.add(st,m,b,"basis",F[b],Y[b],alpha=int(b=="D"))
        self.add(st,m,"C06","direct_combo",F["C06"],Y["C06"],alpha=1)
        for k,c in C.items():
            y=records.combine(Y,c)
            self.add(st,m,k,"reconstructed_combo",combinations[k],y,alpha=float(c[0]))
            if k=="C06":
                out["direct_F_rel"]=rel(combinations[k],F[k])
                need(out["direct_F_rel"]<=1e-12,"direct_F")
                out["controls"].extend(check_pair(m,y,Y[k],"C06_direct",k))
        # Independent endpoint assembly, external components and C06 solve.
        alt=fe.build(self.r,self.s,independent=True)
        f=sum(records.components(alt).values())
        u=fe.solve(alt,{"C06":f})["C06"]
        need(rel(f,F["C06"])<1e-10 and fe.check(alt,f,u)["passed"],"independent_C06")
        out["controls"].extend(check_pair(m,u,Y["C06"],"independent_assembly","C06"))
        only=np.zeros_like(f)
        only[m["fixed"]]=np.arange(1,len(m["fixed"])+1)*137.
        unit=fe.solve(m,{"only":only})["only"]
        need(fe.check(m,only,unit)["passed"] and not unit["u"].any() and not unit["N"].any()
             and np.array_equal(unit["R"],-only),"constrained_only")
        out["pure_support_pass"]=True

    def damage(self):
        h=self.h
        for i,bar in enumerate(self.v["single"]):
            ids=[bar["member_id"]]
            d=bar["d"]
            delta=weight_delta(h,ids,d)
            variants={}
            for mode in "MAG":
                m=state_model(h,ids,d,mode)
                group="A_control" if mode=="A" else "single"
                scope="control" if mode=="A" else "main"
                st=self.state(mode+str(i+1),m,ids,d,mode,scope,group=group)
                F={"C06":sum(records.components(m).values()),"W+X":m["forces"]["W+X"]}
                y=fe.solve(m,F)
                for case in F:
                    alpha=int(case=="C06")
                    expected=self.loads[case]+(alpha*delta if mode=="G" else 0.)
                    force_rel=rel(F[case],expected)
                    need(force_rel<=1e-12,"alpha_delta")
                    self.add(st,m,case,"direct_combo" if alpha else "basis",F[case],y[case],alpha=alpha)
                    self.out["responses"][-1].update(delta_F_rel=force_rel,
                        delta_F_N=np.linalg.norm(F[case]-self.loads[case]))
                variants[mode]=m,y
            M,A,G=[variants[k][0] for k in "MAG"]
            need((A["K"]-G["K"]).nnz==0 and (A["M"]-G["M"]).nnz==0 and
                 (M["M"]-h["M"]).nnz==0,"mass_stiffness_control")
            for a,b,k in (("M","A","C06"),("M","A","W+X"),("G","A","W+X")):
                checks=check_pair(h,variants[a][1][k],variants[b][1][k],a+b,k)
                self.out["mechanism"].extend(dict(**r,member=ids[0],role=bar["role"],d=d,
                  AG_same_KM=True,M_same_mass=True) for r in checks)
        ids=self.v["region"]
        if ids:
            need(len(set.intersection(*[set(self.r["l1"]["members"][int(k)-1]["ends"]) for k in ids]))==1,"adjacency")
            for mode in "MG":
                m=state_model(h,ids,.25,mode)
                st=self.state("region_"+mode,m,ids,.25,mode,"region",group="region")
                F={"C06":sum(records.components(m).values()),"W+X":m["forces"]["W+X"]}
                y=fe.solve(m,F)
                for k in F:
                    alpha=int(k=="C06")
                    need(rel(F[k],self.loads[k]+(alpha*weight_delta(h,ids,.25) if mode=="G" else 0.))<1e-12,"region_F")
                    self.add(st,m,k,"direct_combo" if alpha else "basis",F[k],y[k],alpha=alpha)

    def conditions(self):
        tag=self.tag
        v,h=self.v,self.h
        if v["independent_node"]:
            f,z=new_load(h,v["independent_node"])
            code="C" if v["conditional"] else "D"
            self.out["projection"]=dict(table=code,source_key="spatial_Z/"+code+"/"+tag,**z)
            y=fe.solve(h,{"Z":f})["Z"]
            self.add(self.out["states"][0],h,"point_Z","ood_direct",f,y,scope="table_"+code,alpha=0)
        if not v["conditional"]:return
        s=self.s
        for code,scale in [("support",1.)]+([("rise095",.95),("rise105",1.05)] if s["family"]!="F1" else []):
            if code=="support":
                r,m=support_variant(h,self.r,s,v["support_node"])
                spec=s
                forces={"C06":self.loads["C06"]}
                info=dict(added_upper_Z=v["support_node"])
            else:
                spec=dict(s,f_ratio=s["f_ratio"]*scale)
                r=generate(spec)
                metrics,errors=inspect(r,spec)
                need(not errors,"curve_geometry:"+str(errors))
                need(r["l0"]["parent_design_id"]==v["parent_design_id"] and
                     r["l1"]["members"]==self.r["l1"]["members"],"curve_parent")
                m=fe.build(r,spec)
                forces={"C06":sum(records.components(m).values()),"fixed_C06":self.loads["C06"]}
                info=dict(ratio=spec["f_ratio"],metrics=metrics,wind=windcheck(m),loads=m["load_balance"],
                          follow_vs_fixed=rel(forces["C06"],forces["fixed_C06"]))
            config=plan.nominal(r)["mech_config_id"]
            spec_check=fe.spectrum(m,spec,rng(2401,"condition",tag,code,9))
            need(spec_check["passed"],"conditional_stability")
            self.out["variants"][code]=dict(**info,spectrum=spec_check,config=config,geometry_id=r["l1"]["geometry_id"])
            for k,a in nominal_arrays(m).items():self.archive["table_C_x"][code+"__"+k]=a
            st=self.state(code,m,scope="table_C",variant=(r["l1"]["geometry_id"],config,m),group=code)
            y=fe.solve(m,forces)
            for k,f in forces.items():self.add(st,m,k,"direct_combo" if k=="C06" else "probe",f,y[k],alpha=1)

    def export(self):
        for kind,arrays in self.archive.items():
            # Original-order inputs and labels never share an archive.
            private=self.role=="test" or kind.startswith(("table_","region","control"))
            base="sealed" if private else "learning"
            self.out["files"][kind]=write_arrays(f"{base}/{self.role}/{self.tag}/{kind}.npz",arrays,private)
        self.out["disk_bytes"]=sum(x["bytes"] for x in self.out["files"].values())

def produce(pair):
    tag,v=pair
    dest=f"audit/{tag}.json.gz"
    if (ROOT/dest).exists():
        out=read(dest)
        need(out["admission_sha"]==sha("admitted.json") and all(sha(a["path"])==a["sha256"]
             for a in out["files"].values()),"cache:"+tag)
        return tag,out["cost"]
    start=prof()
    try:
        task=Producer(tag,v)
        task.healthy()
        task.damage()
        task.conditions()
        task.export()
        task.out.update(cost=elapsed(start),admission_sha=sha("admitted.json"))
        save(dest,task.out)
        return tag,task.out["cost"]
    except Exception:
        save(f"failures/{tag}_{time.time_ns()}.json",dict(tag=tag,error=traceback.format_exc()))
        raise

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    v=models()
    need(sha("admitted.json")==read("geometry_summary.json")["source_sha"]["admitted.json"],"roster_changed")
    probe=[r["seat_id"] for r in csvrows("geometry_probe.csv")]
    lock("production_plan.json",dict(roster=sha("admitted.json"),rules=sha("rules.json"),basis=B,
         probes=probe,version="batch1a-1",access="train/dev main separate from DPAPI sealed blind and diagnostic data"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[]
        for tag,cost in pool.map(produce,[(k,v[k]) for k in probe]):
            rows.append(dict(tag=tag,**cost,disk_bytes=read(f"audit/{tag}.json.gz")["disk_bytes"]))
        table("production_probe.csv",rows)
        print("probe",rows,flush=True)
        if not args.probe:
            for i,(tag,cost) in enumerate(pool.map(produce,[(k,p) for k,p in v.items() if k not in probe]),6):
                if i%10==0: print("parents",i,tag,cost,flush=True)

if __name__=="__main__":main()
