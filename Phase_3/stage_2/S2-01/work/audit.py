"""Executor checks only. No new cut selection, fitting or model choice."""
import itertools
from collections import defaultdict
def physical_check():
    # Check paired shifts against direct two-load equilibrium, after submission.
    truth={(int(r["g"]),int(r["row"])):r for r in rows(historical(OBS,"truth.csv"))}
    out=[]
    for g in G:
        bounds()
        x=registry(g)
        with np.load(historical(OBS,f"cache/{g}.npz"),allow_pickle=False) as f:
            p=len(x["pick"])
            delta=f["delta"][:,:p]
            fixed=f["fix01"]
            shift=(f["loadplus"]-delta)/.05
            support=f["support"]-delta
            cases=f["row"]
        free=x["free"]
        xyz=x["xyz_m"]
        ends=x["connectivity"]
        L=x["length_m"]
        m=len(L)
        vec=(xyz[ends[:,1]]-xyz[ends[:,0]])/L[:,None]
        b=sparse.csr_matrix((np.c_[-vec,vec].ravel(),(3*ends[:,:,None]+np.arange(3)).ravel(),np.arange(0,6*m+1,6)),
                            shape=(m,xyz.size))[:,free]
        K0=x["area_m2"]*x["E_Pa"]/L
        f=x["force"].reshape(2,-1).T[free]
        ids={v:i for i,v in enumerate(x["member_ids"])}
        slot=np.searchsorted(free,3*x["pick"]+2)
        # Eliminate the extra restrained X by one reaction, holding case stiffness fixed.
        mx=np.flatnonzero(free%3==0)[-1]
        unit=np.zeros(len(free))
        unit[mx]=1.
        err1=err2=err3=0.
        for j,key0 in enumerate(cases):
            row=truth[g,int(key0)]
            k=K0.copy()
            for name,d in (("member","d"),("member2","d2")):
                if row[name]:k[ids[row[name]]]*=1.-float(row[d])
            K=(b.T@sparse.diags(k)@b).tocsc()
            sol=splu(K).solve(np.column_stack((f,unit)))
            actual=sol[slot,:2]*1000
            extra=-sol[slot,2:3]*(sol[mx,:2]/sol[mx,2])*1000
            err1=max(err1,float(np.max(abs(actual-shift[j]))))
            err2=max(err2,float(np.max(abs(extra-support[j]))))
            clean=actual-x["base"]
            err3=max(err3,float(np.max(abs((fixed[j]-clean)-(delta[j]-clean)*(.01/x["sigma"])))))
        out.append(dict(g=g,n=len(cases),x_dof0=free[mx],load_shift_source_err_mm=err1,
                        support_shift_err_mm=err2,fixed_pair_err_mm=err3))
    csvout(W/"physical_checks.csv",out)
    return out
def check_mc():
    streams=set()
    lower=0
    for phase,name,N in (("cal","cuts",9999),("verify","null_check",10000)):
        a=rows(W/(name+".csv"))
        assert len(a)==240
        for mc,u in zip(a[::2],a[1::2]):
            assert mc["line"]=="mc" and u["line"]=="union"
            assert mc["stream"]==u["stream"] and mc["stream"] not in streams
            streams.add(mc["stream"])
            assert int(mc["dim"])==2*int(mc["p"])-2*(mc["projection"]=="proj")
            assert sha(W/mc["evidence"])==mc["sha256"]==u["sha256"]
            ar=contents(W/mc["evidence"])
            assert all(len(arr)==N for arr in ar.values())
            if phase=="cal":
                assert np.sort(ar["score"])[9499]==float(mc["cut"])
                lower+=int(float(mc["cut"])<float(u["cut"]))
            for r in (mc,u):
                al=(ar["score"]>float(r["cut"])) & ar["improved"]
                assert np.array_equal(al,ar[r["line"]+"_alarm"])
                assert np.array_equal(al & (ar["first_n"]>3),ar[r["line"]+"_refusal"])
                assert int(al.sum())==int(r["alarms"])
    assert len(streams)==240
    return lower

def validate_scores():
    c={(r["g"],r["noise"],r["projection"],r["line"]):float(r["cut"]) for r in rows(W/"cuts.csv")}
    scoped=Counter()
    a=defaultdict(dict)
    with (W/"submitted.csv").open(newline="") as f,(W/"scored.csv").open(newline="") as h:
        for v,r in itertools.zip_longest(csv.DictReader(f),csv.DictReader(h)):
            assert all(v[k]==r[k] for k in ("g","row","noise","projection","line","scenario","alarm","refusal"))
            g,n,p,line,s=v["g"],v["noise"],v["projection"],v["line"],v["scenario"]
            if int(v["applicable"]):
                alarm=int(float(v["score"])>c[g,n,p,line] and int(v["improved"]))
                assert alarm==int(r["alarm"])
                if line=="mc":assert alarm==int(float(v["p_mc"])<=.05 and int(v["improved"]))
            assert int(r["sent"])<=3 and int(r["top_hit"])<=int(r["alarm"]) and int(r["unique_hit"])<=int(r["top_hit"])
            assert int(r["wrong_rods"])+int(r["recovered"])==int(r["sent"])
            scope=r["scope"]
            scoped[n,p,line,s,scope]+=1
            a[n,p,line,s,scope][int(g),int(v["row"])]=[int(r[k]) for k in ("alarm","top_hit","unique_hit")]
    assert len(scoped)==192 and all(v==(120 if k[-1]=="pair" else 360) for k,v in scoped.items())
    out=[]
    counts=np.zeros((10000,30))
    ix=np.random.Generator(np.random.PCG64(2026122302)).integers(0,30,size=(10000,30))
    np.add.at(counts,(np.arange(10000)[:,None],ix),1./30)
    for key1,d in a.items():
        n,p,line,s,scope=key1
        refs=[]
        if s!="base":refs.append((n,"base"))
        if n=="fixed":refs.append(("main",s))
        for rn,rs in refs:
            d0=a[rn,p,line,rs,scope]
            assert d.keys()==d0.keys()
            diff=np.array([np.subtract(d[k],d0[k]) for k in sorted(d)])
            draws=counts@diff.reshape(30,-1,3).mean(axis=1)
            for j,metric in enumerate(("alarm","top_hit","unique_hit")):
                if j and scope=="healthy" or j==2 and scope=="pair":continue
                lo,hi=np.quantile(draws[:,j],[.025,.975])
                out.append(dict(noise=n,scenario=s,reference_noise=rn,reference_scenario=rs,projection=p,
                                line=line,scope=scope,metric=metric,n=len(diff),added=int((diff[:,j]>0).sum()),
                                lost=int((diff[:,j]<0).sum()),delta=diff[:,j].mean(),lo=lo,hi=hi))
    csvout(W/"stress_pairs.csv",out)
    return sum(scoped.values())

def main():
    assert submitted
    assert len(rows(W/"transfer.csv"))==7872
    assert len(rows(W/"null_summary.csv"))==328
    assert len(rows(W/"paired.csv"))==26568
    assert len(rows(W/"strata.csv"))==864
    assert len(rows(W/"online.csv"))==57600
    for phase in phases[:-1]:
        z=obj(W/(phase+"_receipt.json"))
        verify_files(z["script"])
        for name,v in z["upstream"].items():
            path=ROOT/name
            assert path==splitpath or path.parent in (REG,OBS,REG/"registry",OBS/"cache")
            read(path,v)
    script_docs=[FRAME/n for n in ("methods.md","results.md","run.py","layout.py","estimate.py","evaluate.py","plan.md")]
    script_docs+=[OBS/n for n in ("core.py","experiment.py","score.py","summaries.py","diagnostics.py")]
    script_docs+=[OLD/"T04-B_Review_KR/decision.md",OLD/"T05b/plan.md",
                  OLD/"astra_phase3_stage1_todo_v1.0_20261221.md",
                  BASE/"stage_2/astra_phase3_stage2_todo_v1.0_20261223.md"]
    for p in script_docs:read(p)
    lower=check_mc()
    nr=validate_scores()
    phys=physical_check()
    maxima={k:max(v[k] for v in phys) for k in phys[0] if k.endswith("_mm")}
    assert max(maxima.values())<1e-7,maxima
    old=summary_of_history()
    csvout(W/"sources.csv",[dict(path=k,sha256=v,kind="reference" if ROOT/k in script_docs else "development")
                           for k,v in old.items()])
    status=dict(phase="executor check",rows=nr,streams=240,mc_below_union=lower,
                paired_physics=maxima,history_files=len(old),total_experiment_s_before_check=prior_seconds,
                elapsed_s=time.perf_counter()-start,peak_MiB=mem())
    dump(W/"validation.json",status)
    print(status,flush=True)
