"""P2.2-A stages. This module has no standalone entry point."""
from collections import Counter
import time
import psutil
import numpy as np
from . import plan,records as rec,apdl,modal
from .plan import ctl,plain,dump,require,BASE,STARS,DELTA,read_table,fingerprint,schema
from ..p2_mechanics import sparse_fe as fe


def check_set(actual,expected):
    require(len(actual)==len(set(actual)) and set(actual)=={tuple(k) for k in expected},"unexpected_or_missing_keys")


def state_name(i,mode,bar,d):
    return f"s{i:02d}_{mode}"+(f"_{bar}_{round(d*10000):04d}" if bar else "")


class Campaign:
    def __init__(self,run,data,meter,counts):
        self.run,self.data,self.meter,self.c=run,data,meter,counts
        self.tables={k:[] for k in ("solver_checks","load_balance","damaged_pairs_manifest","anchor_manifest",
            "gradient_manifest","regression_manifest","modal_checks","direct_manifest","comparisons","apdl_channels",
            "timings","spectrum_checks","combination_checks","ood_candidates","anchor_scan","state_differences")}
        self.cache={}
        self.done=set()
        self.main=[]
        self.cross=[]
        self.scenario={}
        self.apdl={}
        self.modal={}
        self.started=time.monotonic()
        self.c.update(healthy=0,core=0,gradients=0,regression=0,main=0,rebuild=0,modal=0,cross=0,steps=0,
                      ood=0,combos=0,scans=0,states=0,anchor_states=0,support_rhs=0,spectra=0)
        self.t=self.tables

    def context(self,i):
        return self.data["seats"][i],self.data["rows"][i]

    def compare(self,m,x,y,kind,k,limit,channels=rec.CHANNELS,hard=True):
        rows=rec.compare(m,x,y,kind,k,limit,channels)
        self.t["comparisons"].extend(dict(state=m["tag"],**row) for row in rows)
        if hard:
            for row in rows:
                require(row["passed"],f"{kind} {m['tag']} {k} {row['channel']} {row['rel']}")
        return rows

    def equilibrium(self,m,loads,solutions,kind):
        out={}
        require(set(loads)==set(solutions),"load_result_set")
        for name,F in loads.items():
            result=fe.check(m,F,solutions[name])
            self.t["solver_checks"].append(dict(state=m["tag"],load_id=name,source=kind,**result))
            require(result["passed"],f"equilibrium {m['tag']} {kind} {name} {result['maximum']}")
            out[name]=result
        return out

    def calculate(self,i,mode="H",bar=None,d=0.,*,scan=False):
        seat,row=self.context(i)
        tag=state_name(i,mode,bar,d)
        if tag in self.cache:
            return self.cache[tag]
        require(tag not in self.done,"duplicate_state "+tag)
        self.c["current_state"]=tag
        start=time.monotonic()
        g=plan.record(row)
        model_path=self.run/"models"/(seat["seat_id"]+".json.gz")
        nominal=plan.nominal(g)
        if mode=="H":
            rec.array_record(model_path,dict(geometry=g,seat=seat,nominal=nominal))
        saved=rec.read_record(model_path)
        require(saved["nominal"]==nominal and saved["geometry"]==g and saved["seat"]==seat and
                nominal["mech_config_id"]==row["config"],"neutral_roundtrip")
        st=plan.state(row["config"],mode,bar,d)
        folder=self.run/"states"/tag
        dump(folder/"state.json",st)
        m=fe.build(g,seat,mode,bar,d)
        m["tag"]=tag
        require(m["checks"]["passed"] and tuple(m["forces"])==BASE,"configuration")
        self.t["load_balance"].extend(dict(state=tag,**v) for v in m["load_balance"])
        spectrum=fe.spectrum(m,seat,plan.rng(9,i))
        dump(folder/"stability.json",spectrum)
        self.t["spectrum_checks"].append(dict(state=tag,**{k:v for k,v in spectrum.items() if k!="evidence"}))
        require(spectrum["passed"],"stiffness "+tag+" "+spectrum["spectral_status"])
        self.c["spectra"]+=1
        # Recreate effective data from the persisted nominal SI record and the state table.
        decoded=ctl.read_json(folder/"state.json")
        item=decoded["damage"][0] if decoded["damage"] else {}
        mode2=("H" if not item else "M" if item["mechanism"]=="axial_modulus_loss" else
               "G" if decoded["self_weight_mode"]=="coupled_self_weight" else "A")
        other=fe.build(saved["geometry"],saved["seat"],mode2,item.get("member_id"),item.get("d",0.),independent=True)
        other["tag"]=tag
        require(all(np.array_equal(m[k],other[k]) for k in ("free","fixed","edges")) and
                other["checks"]["passed"],"neutral_dof")
        loads={"C06":sum(rec.components(m).values())}
        rebuilt={"C06":sum(rec.components(other).values())}
        ood=None
        ledger=[]
        if mode=="H":
            integration=self.run/"models"/(seat["seat_id"]+"_surfaces.npz")
            rec.save_arrays(integration,**m["geometric_loads"])
            probe=fe.support_probe(m)
            dump(folder/"support_probe.json",probe)
            require(probe["passed"],"support_nullspace")
            self.c["support_rhs"]+=3
            try:
                ood,ledger=fe.ood(m,g)
            except Exception as exc:
                self.t["ood_candidates"].extend(dict(state=tag,**v) for v in getattr(exc,"ledger",[]))
                raise
            self.t["ood_candidates"].extend(dict(state=tag,**v) for v in ledger)
            point=ledger[-1]["node_id"]
            index=other["node_ids"].index(point)*3+2
            testing=np.zeros(other["xyz"].size)
            testing[index]=-1000.
            require(np.array_equal(testing,ood) and index in other["free"],"OOD_reconstruction")
            loads=m["forces"]|loads|{"OOD":ood}
            rebuilt=other["forces"]|rebuilt|{"OOD":testing}
        elif i==0 and mode in "MAG" and d==.25 and bar==getattr(self,"anchor",None):
            loads["W+X"]=m["forces"]["W+X"]
            rebuilt["W+X"]=other["forces"]["W+X"]
        for k in loads:
            delta=np.linalg.norm(loads[k]-rebuilt[k])/max(1.,np.linalg.norm(loads[k]))
            require(np.isfinite(delta) and delta<=1e-10,"independent_force "+tag+k)
        ref=self.run/"models"/(seat["seat_id"]+"_surfaces.npz")
        record,truth=rec.contract(g,nominal,st,m,other,self.data["combos"],ref.relative_to(self.run).as_posix(),ood,ledger)
        solution=fe.solve(m,loads)
        neutral=fe.solve(other,rebuilt)
        if scan and rec.strength(self.scenario["H"]["sol"]["C06"],solution["C06"],m["free"])["dual"]:
            loads["W+X"]=m["forces"]["W+X"]
            rebuilt["W+X"]=other["forces"]["W+X"]
            solution.update(fe.solve(m,{"W+X":loads["W+X"]}))
            neutral.update(fe.solve(other,{"W+X":rebuilt["W+X"]}))
        checks=self.equilibrium(m,loads,solution,"Python_FP64")
        self.equilibrium(other,rebuilt,neutral,"neutral_rebuilt")
        for k in loads:
            self.compare(m,neutral[k],solution[k],"neutral",k,1e-12)
        if mode=="H":
            combo={k:rec.combine(solution,c) for k,c in self.data["combos"].items()}
            base=np.column_stack([loads[k] for k in BASE])
            all_F={k:base@v for k,v in self.data["combos"].items()}
            summaries=self.equilibrium(m,all_F,combo,"superposition")
            self.compare(m,combo["C06"],solution["C06"],"C06_python","C06",1e-12)
            for k,test in summaries.items():
                self.t["combination_checks"].append(dict(state=tag,case=k,**rec.fp(m,all_F[k]),**test))
            diag=fe.diagnostics(m,combo)
            ctl.table(folder/"members.csv",plain(diag["members"]))
            dump(folder/"deflection.json",diag["deflection"])
            self.c["combos"]+=24
            self.c["ood"]+=1
        export=time.monotonic()
        log=folder/"checks.json"
        dump(log,dict(static=checks,timings=m["timings"],independent_timings=other["timings"],configuration=m["checks"]))
        raw=folder/"responses.npz"
        def payload(names):
            return {k+"_"+ch:v for k in names for ch,v in (solution[k]|{"F":loads[k]}).items()}
        rec.save_arrays(raw,**payload([k for k in loads if k!="OOD"]))
        if mode=="H":
            rec.save_arrays(self.run/"ood_eval"/(tag+".npz"),**payload(["OOD"]))
        direct=rec.verify_outputs(self.run,record,truth,m,loads,solution,checks,raw,log)
        # Only references to shared geometry and nominal properties in per-state storage.
        meta=dict(model=model_path.relative_to(self.run).as_posix(),configuration=row["config"],state=st,
                  E_Pa=m["E"],area_m2=m["A"],mass_kg=m["mass"],area_self_weight_m2=m["Aweight"])
        rec.array_record(folder/"model_state.json.gz",meta)
        # Derive two independent storage identities instead of leaving the joint ID
        # on an incomplete record. The distribution-only validation needs no holdout.
        from .contracts import localize, surface_binding, holdout
        l3,l4=record["l3"],record["l4"]
        if mode=="H":
            extra3=l3.pop("ood_loads")
            extra4=[r for r in l4["labels"] if r["case_id"]=="OOD"]
            l4["labels"]=[r for r in l4["labels"] if r["case_id"]!="OOD"]
        localize(l3,l4,surface_binding(saved,ref))
        if mode=="H":
            extra3,extra4=holdout(l3,extra3,extra4)
            for layer,split in (("l3",extra3),("l4",extra4)):
                rec.array_record(self.run/"ood_eval"/(tag+"_"+layer+".json.gz"),split)
        for layer in ("l3","l4"):
            rec.array_record(folder/(layer+".json.gz"),record[layer])
        stored=record|{k:rec.read_record(folder/(k+".json.gz")) for k in ("l3","l4")}
        checked=schema.validate_record(stored,"verified_response",truth)
        require(set(checked["response_keys"])=={k for k in direct if k[4]!="OOD"},"stored_response_keys")
        timing=plain(dict(state=tag,seat=seat["seat_id"],scale=seat["scale"],star=seat["star"],
                          elapsed_s=time.monotonic()-start,export_io_s=time.monotonic()-export,
                          peak_bytes=psutil.Process().memory_info().peak_wset,**m["timings"]))
        self.t["timings"].append(timing)
        result=dict(m=m,st=st,loads=loads,sol=solution,keys=direct,tag=tag,folder=folder,seat=seat,row=row,
                    wall=timing["elapsed_s"])
        self.done.add(tag)
        self.c["states"]+=1
        self.c["rebuild"]+=len(loads)
        if not scan:
            self.register(result)
        return result

    def register(self,item,only=None):
        for key in item["keys"]:
            k=key[4]
            if only and k not in only:
                continue
            require(key not in self.main,"duplicate_direct_key")
            self.main.append(key)
            self.t["direct_manifest"].append(dict(tag=item["tag"],parent=item["row"]["closure_group_id"],
               seat=item["seat"]["seat_id"],role=item["seat"]["role"],case_id=k,key=key,
               response_path=(("ood_eval/"+item["tag"]+".npz") if k=="OOD" else "states/"+item["tag"]+"/responses.npz"),
               **rec.fp(item["m"],item["loads"][k])))
        self.c["main"]=len(self.main)

    def run_job(self,n,item):
        entry=self.data["jobs"][n-1]
        job=entry["job"]
        m=item["m"]
        self.c["current_job"]=job
        require(entry["seat_id"]==item["seat"]["seat_id"] and entry["mode"]==m["mode"],"job_assignment")
        path=self.run/"apdl_pairs"/job
        directory=self.run/"_ansys_tmp"/job
        comps=rec.components(m)
        loads={k:item["loads"][k] for k in entry["load_ids"].split("|")}
        if n==1:
            matrix=np.stack(list(comps.values()))
            indices=np.flatnonzero((matrix.min(axis=0)<0)&(matrix.max(axis=0)>0))
            require(len(indices),"missing_C06_overlap")
            j=int(indices[0])
            dump(path/"overlap.json",dict(index=j,node=m["node_ids"][j//3],axis="XYZ"[j%3],
                  factors={"D":1.,"Lr":.75,"W+X":.45},weighted_N={k:v[j] for k,v in comps.items()},
                  total_N=loads["C06"][j],overlapping_dofs=len(indices)))
        modes=int(entry["modal"])
        count=0
        if modes:
            ref=modal.reference(m)
            dump(path/"modal_python.json",ref)
            require(ref["passed"],"Python_modal")
            count=ref["n_modes"]
        spec=apdl.write_job(directory,m,loads,comps,count,job)
        dump(path/"plan.json",dict(expected=spec,source=item["tag"],direct_keys=item["keys"],
                                   forces={k:rec.fp(m,v) for k,v in loads.items()}))
        require(fingerprint(directory/"input.dat")["sha256"]==spec["deck_sha256"],"deck_changed")
        self.meter.tick("preflight_"+job)
        entry_actual=self.meter.launch(directory,entry,item["seat"]["scale"],12-n)
        response,checks=apdl.read_job(directory,m,loads,comps,count,job)
        dump(path/"active_checks.json",checks)
        require(checks["passed"] and set(response)==set(loads),"active_model")
        entry_actual.update(license_wait_s=checks["license_wait_s"],load_steps=len(loads),analysis_segments=1+modes)
        self.c["steps"]+=len(loads)
        rec.save_arrays(path/"responses.npz",**{k+"_"+ch:v for k in response for ch,v in response[k].items()})
        for k in loads:
            sol=response[k]
            nominal=item["sol"][k]
            physical=plan.key(item["row"]["geometry_id"],item["row"]["config"],item["st"],k,"MAPDL212")
            require(physical not in self.cross,"duplicate_cross_key")
            self.cross.append(physical)
            for row in self.compare(m,nominal,sol,"cross",k,1e-6):
                self.t["apdl_channels"].append(dict(job=job,key=physical,**row))
            self.compare(m,nominal,{"N":sol["native_N"]},"cross_native",k,1e-6,("N",))
            self.c["cross"]+=3
        if n<=9:
            coeff=self.data["combos"]["C06"]
            self.compare(m,rec.combine(response,coeff),response["C06"],"C06_MAPDL","C06",1e-12)
            raw=np.column_stack([response[k]["native_N"] for k in BASE])@coeff
            self.compare(m,{"N":raw},{"N":response["C06"]["native_N"]},"native_storage_diagnostic",
                         "C06",1e-12,("N",),hard=False)
        if modes:
            audited=modal.audit(directory,m,ref,job)
            dump(path/"modal_checks.json",audited)
            self.t["modal_checks"].append(dict(job=job,tag=m["tag"],passed=audited["passed"],metrics=audited))
            require(audited["passed"],"modal_cross "+job+" "+str(audited.get("errors")))
            self.modal[m["mode"]]=audited
            self.apdl[m["mode"]]=response
            self.scenario[m["mode"]]=item
            self.c["modal"]+=1
        entry_actual["status"]="passed"
        dump(path/"completion.json",entry_actual)
        self.c["current_job"]=""
        print("CHECKED",job,self.c["cross"],flush=True)

    def pair(self,healthy,damaged):
        m=damaged["m"]
        j=m["target"]
        F0,F1=(s["loads"]["C06"] for s in (healthy,damaged))
        measure=rec.strength(healthy["sol"]["C06"],damaged["sol"]["C06"],m["free"])
        row=damaged["row"]
        return dict(seat_id=row["seat_id"],role=row["role"],use=row["use"],parent_group=row["closure_group_id"],
                    parent_design_id=row["parent_design_id"],geometry=row["geometry_id"],config=row["config"],
                    member_id=m["member"],member_role=m["roles"][j],mode=m["mode"],
                    mechanism=damaged["st"]["damage"][0]["mechanism"],d=m["d"],
                    weight=damaged["st"]["self_weight_mode"],combination="C06",
                    healthy_key=next(k for k in healthy["keys"] if k[4]=="C06"),
                    damaged_key=next(k for k in damaged["keys"] if k[4]=="C06"),
                    healthy_force_sha=rec.fp(m,F0)["force_sha256"],damaged_force_sha=rec.fp(m,F1)["force_sha256"],
                    **measure,passed=True)

    def choose(self):
        first=self.scenario["H"]
        for bar in sorted(first["m"]["member_ids"],key=int):
            damaged=self.calculate(0,"M",bar,.25,scan=True)
            row=self.pair(first,damaged)
            self.t["anchor_scan"].append(row|dict(elapsed_s=damaged["wall"],ordinal=self.c["scans"]+1))
            self.c["scans"]+=1
            if row["dual"]:
                self.anchor=bar
                self.expected=plan.planned(self.data,bar)
                dump(self.run/"expected_locked.json",self.expected)
                self.register(damaged)
                self.cache[damaged["tag"]]=damaged
                self.c.update(anchor=bar,main_expected=len(self.expected["main"]),overlap=self.expected["overlap"])
                return
            if bar in self.data["rows"][0]["core"]:
                # A weak screened state still belongs in the frozen core. Reuse its verified C06.
                self.cache[damaged["tag"]]=damaged
                self.register(damaged)
        raise ValueError("no_dual_strong")

    def deltas(self):
        models={k:v["m"] for k,v in self.scenario.items()}
        m=models["A"]
        h=models["H"]
        j=m["target"]
        weight=np.zeros_like(h["xyz"])
        weight[m["edges"][j],2]=-.5*9.81*h["mass"][j]
        expected=weight.ravel()*(-.25)
        for mode in "MAG":
            model=models[mode]
            ratio=np.ones(len(m["L"]))
            ratio[j]=.75
            for k,factor in (("A",ratio if mode!="M" else 1.),("E",ratio if mode=="M" else 1.),
                             ("mass",ratio if mode!="M" else 1.),("ball_mass",1.),("other_mass",1.)):
                require(np.allclose(model[k],h[k]*factor,atol=0.,rtol=1e-12),"target_only "+k)
        for src in ("python","apdl"):
            solutions=self.apdl if src=="apdl" else {k:v["sol"] for k,v in self.scenario.items()}
            for case,alpha in (("C06",1.),("W+X",0.)):
                Y={mode:s[case] for mode,s in solutions.items()}
                F={mode:v["F"] if src=="apdl" else self.scenario[mode]["loads"][case] for mode,v in Y.items()}
                self.compare(m,Y["M"],Y["A"],"M_A_"+src,case,1e-12)
                if not alpha:
                    self.compare(m,Y["G"],Y["A"],"G_A_"+src,case,1e-12)
                df=F["G"]-F["A"]
                kd=m["K"]@(Y["G"]["u"]-Y["A"]["u"])
                dr=Y["G"]["R"]-Y["A"]["R"]
                f,c=m["free"],m["fixed"]
                force_norm=max(1.,sum(np.linalg.norm(F[k][f]) for k in "GA"))
                reaction_norm=max(1.,sum(np.linalg.norm(Y[k]["R"][c]) for k in "GA"))
                eF=max(np.linalg.norm(F[k]-F["H"]-(alpha*expected if k=="G" else 0))/
                       max(np.linalg.norm(alpha*expected) if k=="G" else 0.,1.) for k in "MAG")
                eF=max(eF,np.linalg.norm(df-alpha*expected)/max(1.,np.linalg.norm(alpha*expected)))
                eu=np.linalg.norm((kd-alpha*expected)[f])/force_norm
                er=np.linalg.norm((kd-df-dr)[c])/reaction_norm
                limit=1e-6 if src=="apdl" else 1e-10
                ok=eF<=1e-10 and max(er,eu)<=limit
                self.t["state_differences"].append(dict(source=src,load=case,alpha=alpha,deltaF_rel=eF,
                    equilibrium=eu,reaction=er,limit=limit,F_norm=force_norm,R_norm=reaction_norm,passed=ok))
                require(ok,"state_difference "+src+case)
        result=modal.compare_states(models,self.modal)
        dump(self.run/"apdl_pairs"/"modal_differences.json",result)
        require(result["passed"],"modal_state_differences")

    def run_all(self):
        from ..p2_mechanics import regression,sensitivity
        healthy=[]
        core={}
        for i in range(36):
            if i and i%6==0:
                self.meter.end()
                self.meter.begin("healthy_"+str(i),seconds=720,mb=320)
            item=self.calculate(i)
            healthy.append(item)
            self.c["healthy"]+=1
            if i in STARS:
                self.run_job(STARS.index(i)+1,item)
                if i==0:
                    dump(self.run/"first_case.json",dict(steps=9,channels=27,modal=True,passed=True,
                        gate="seat_00 health passed",tests=self.c["tests_pass"],elapsed_s=time.monotonic()-self.started))
                    self.choose()
            if i%3==2:
                self.meter.tick(item["tag"])
        for n,mode in enumerate("MAG",10):
            x=self.calculate(0,mode,self.anchor,.25)
            self.run_job(n,x)
            self.c["anchor_states"]+=1
            self.t["anchor_manifest"].append(self.pair(healthy[0],x)|dict(job=f"d{n}",wind_key=x["keys"][-1],
                    mapdl_keys=self.cross[-2:],scan_count=self.c["scans"]))
        self.deltas()
        for i,seat in enumerate(self.data["rows"]):
            if i%6==0:
                self.meter.end()
                self.meter.begin("paired_"+str(i),seconds=900,mb=384)
            for j,bar in enumerate(seat["core"]):
                damaged=self.calculate(i,"M",bar,.25)
                row=self.pair(healthy[i],damaged)
                require(row["member_role"]==plan.ROLES[j] and row["healthy_force_sha"]==row["damaged_force_sha"],
                        "core_assignment")
                if i in (0,13,24) and j==0:
                    core[i]=damaged
                self.t["damaged_pairs_manifest"].append(row)
                self.c["core"]+=1
            if i%3==2:
                self.meter.tick(self.c["core"])
        for j,(i,bar,mode) in enumerate(self.expected["gradients"]):
            if j%3==0:
                self.meter.end()
                self.meter.begin("derivatives_"+str(j),seconds=1000,mb=448)
            studies={0.:healthy[i]}
            for d in DELTA:
                studies[d]=self.calculate(i,mode,bar,d)
            models={d:x["m"] for d,x in studies.items()}
            solutions={d:x["sol"]["C06"] for d,x in studies.items()}
            location=self.run/"gradients"/f"direction{j:02d}"
            rows=sensitivity.evaluate(models,solutions,location)
            keys=[next(v for v in x["keys"] if v[4]=="C06") for x in studies.values()]
            self.t["gradient_manifest"].extend(dict(r,direction=j,seat_id=f"seat_{i:02d}",mode=mode,member_id=bar,
                                                      evaluation_keys=keys) for r in rows)
            require(len(rows)==8 and all(r["passed"] for r in rows),"gradient_failed "+str(j))
            self.c["gradients"]+=1
            self.meter.tick(j)
        self.meter.end()
        self.meter.begin("FE_regressions",seconds=420,mb=192)
        for i in (0,13,24):
            for x in (healthy[i],core[i]):
                rows=regression.evaluate(plan.record(x["row"]),x["seat"],x["m"],self.run/"regression"/x["tag"])
                self.t["regression_manifest"].extend(dict(r,tag=x["tag"],source_C06=x["keys"][0 if x["m"]["mode"]!="H" else 8])
                                                      for r in rows)
                require(len(rows)==6 and all(r["passed"] for r in rows),"regression_failed")
                self.c["regression"]+=1
        check_set(self.main,self.expected["main"])
        check_set(self.cross,self.expected["cross"])
        cross=self.t["apdl_channels"]
        require(len({(tuple(r["key"]),r["channel"]) for r in cross})==len(cross)==261 and
                self.c["healthy"]==36 and self.c["core"]==108 and self.c["modal"]==4 and
                self.c["ood"]==36 and self.c["combos"]==864 and self.c["gradients"]==19 and
                self.c["regression"]==6 and self.c["steps"]==87 and self.c["anchor_states"]==3 and
                len(self.t["gradient_manifest"])==152 and len(self.t["regression_manifest"])==36 and
                Counter(r["role"] for r in self.t["damaged_pairs_manifest"])==dict(T=36,V=18,B=18,R=36),
                "D_denominators")
        self.c.update(dual=sum(r["dual"] for r in self.t["damaged_pairs_manifest"]),
            tangent_rhs=sum(r["rhs_count"] for r in self.t["gradient_manifest"]),
            regression_rhs=sum(r["additional_rhs"] for r in self.t["regression_manifest"]))
        self.meter.tick("passed_D")

    def export(self):
        for name,rows in self.t.items():
            if rows:
                ctl.table(self.run/(name+".csv"),plain(rows))
        self.c["elapsed_wall_s"]=time.monotonic()-self.started
        self.c["summary"]={k:{"rows":len(rows),"passed":sum(r.get("passed") is True for r in rows)
                              if any("passed" in r for r in rows) else None}
                           for k,rows in self.t.items()}
        groups={}
        for r in self.t["comparisons"]:
            k=r["check"]+"."+r["channel"]
            entry=groups.setdefault(k,dict(total=0,passed=0,max_rel=0.,max_abs=0.))
            entry["total"]+=1
            entry["passed"]+=int(r["passed"])
            entry["max_rel"]=max(entry["max_rel"],r["rel"])
            entry["max_abs"]=max(entry["max_abs"],r["max_abs"])
        self.c["errors"]=groups
        for name,field in (("load_balance","nodal_rel"),("load_balance","resultant_rel"),("load_balance","moment_rel"),
                           ("solver_checks","maximum"),("spectrum_checks","max_eigen_residual"),
                           ("gradient_manifest","error"),("regression_manifest","max_error")):
            self.c["worst_"+field]=max((r[field] for r in self.t[name] if r.get(field)!=None),default=None)
