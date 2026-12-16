"""Disaggregate retained errors and supplementary controls. Uses saved fields only."""
from tables import *
def responses():
    perf=defaultdict(list);worst=defaultdict(list);equiv=[];failed=[];near=[];maximum=np.zeros(3);n=0
    for t in L["test"]+L["C"]:
        data,_=parent_records(t)
        for r in data:
            if not int(r["valid"]):failed.append(r)
            if any(int(r["near_"+q]) for q in Q):near.append(r)
            if r["model"]=="LU":
                maximum=np.maximum(maximum,[float(r[q]) for q in Q]);n+=1
            if "_eps6_" in r["model"]:perf[r["model"],r["scale"]].append(r)
            if r["group"]=="A" and "87" not in r["model"]:worst[r["model"],r["scale"]].append(r)
        if t in L["C"]:continue
        x=unpack("inputs/"+t+".npz")
        for i in "123":
            a,b="A"+i,"M"+i
            ea=state(x,a);eb=state(x,b)
            idx,=np.flatnonzero(ea<state(x,"H")*(1-1e-12))
            for k in ("direct_combo__C06","basis__W+X"):
                fa=x[a+"__"+k+"_F"];fb=x[b+"__"+k+"_F"]
                d=float(np.max(np.abs(ea-eb)/eb));f=float(norm(fa-fb))
                need(f==0 and d<1e-12,"A equivalence")
                equiv.append(dict(tag=t,member=x["member_ids"][idx],role=x["member_role"][idx],load=k,d=1-ea[idx]/state(x,"H")[idx],
                     stiffness_rel=d,force_diff_N=f,preselected_for_FD=int(t in L["fd"] and x["member_ids"][idx] in L["fd"][t])))
    savecsv("tables/E_fixed_A.csv",equiv)
    savecsv("failures/A_tail.csv",[r for x in worst.values() for r in sorted(x,key=lambda i:-float(i["E"]))[:5]])
    tails=[]
    for m in sorted({k[0] for k in worst}):
        for part in ("all","ID","OOD","S1","S2","S3","S4","S5"):
            rg=[r for (arm,sc),v in worst.items() if arm==m for r in v if part in ("all",sc,region(r["tag"]))]
            tails.append(dict(method=model(m),model=m,subset=part,parents=len({r["tag"] for r in rg}),loads=len(rg),
                       P95=np.quantile([float(r["E"]) for r in rg if int(r["valid"])],.95)))
    savecsv("tables/A_load_P95.csv",tails+[dict(method=m,model="seed_mean",subset=s,parents=z[0]["parents"],
          loads=z[0]["loads"],P95=avg(z,"P95")) for (m,s),z in group(tails,"method","subset").items()])
    savecsv("tables/convergence.csv",[dict(model=m,scale=s,total=len(v),failed=sum(1-int(i["valid"]) for i in v),
             max_residual=max(float(i["residual"]) for i in v),mean_steps=avg(v,"steps"),max_steps=max(int(i["steps"]) for i in v))
             for (m,s),v in perf.items()])
    res=dict(FE_cases=n,max_FE=maximum,invalid=len(failed),near_total_rows=len(near),epsilon_executions=sum(map(len,perf.values())),
             A_controls=len(equiv),A_selected=sum(i["preselected_for_FD"] for i in equiv))
    save("response_report.json",res);print(res)
def extra():
    # The inputs only use EA and external force. Fixed-force A has the identical
    # tangent to M. Record its linked subsample explicitly, without new FE solves.
    controls=[];bad=[];empty=[];ledger=[];sampled=[]
    for t in L["E"]:
        x=unpack("inputs/"+t+".npz");tally=rows(O/"bars"/t/"parents.csv")
        for r in tally:
            if r["role"]!="all" and not int(r["strong_valid"]):empty.append(r)
            if r["role"]=="all" and r["d"]=="0.1":
                ledger.append({k:r[k] for k in ("tag","model","mode","q","total","strong","wins","relative","weak_abs","hop2_n","hop2_rel","hop3_n","hop3_rel")})
        ids=x["member_ids"];reg="|".join(ids[x["region_G__A"]<x["H__A"]])
        for r in rows(O/"bars"/t/"other.csv"):
            region=r["probe"].startswith("region");wind=r["probe"].endswith("wind")
            controls.append(dict(member=reg if region else r["probe"].split("_")[0],scope="region" if region else "single",
                load="W+X" if wind else "C06",mechanism="M/A/G" if wind else r["probe"][-1],d=0,**r))
        for m in sorted({r["model"] for r in tally}):
            for mode in "MG":
                path="bars/"+t+"/"+mode+"_"+m+".npz";z=unpack(path)
                need(np.array_equal(ids,z["member"]),"rod order")
                for j,q in enumerate(Q):
                    mask=z["strong"][j];den=int(mask.sum())
                    for k in (0,1):
                        key=str(k);sel=mask&z["valid"+key][j];cos=z["cos"+key][j];ratio=z["ratio"+key][j]
                        if mode=="M":
                            for mem in L["fd"][t]:
                                p,=np.flatnonzero(ids==mem)
                                sampled.append(dict(tag=t,member=mem,role=z["role"][p],load="C06",mechanism="A",equivalent="M",model=m,q=q,
                                    d=.1*k,strong=int(mask[p]),valid=int(z["valid"+key][j,p]),cos=cos[p],ratio=ratio[p],source=path))
                        for reason,ix in (("negative",np.flatnonzero(sel&(cos<0))),("strong_invalid",np.flatnonzero(mask&~sel)),
                                 ("not_beating_zero",np.flatnonzero(mask&(z["error"][j]>=z["den"][j])) if k else [])):
                            if not len(ix):continue
                            ii=ix[np.nanargmax(z["error"][j,ix]/z["den"][j,ix])] if reason=="not_beating_zero" else (ix[np.argmin(cos[ix])] if reason=="negative" else ix[0])
                            bad.append(dict(tag=t,model=m,q=q,mode=mode,d=.1*k,reason=reason,count=len(ix),strong=den,total=len(ids),
                                member=ids[ii],role=z["role"][ii],cos=cos[ii],ratio=ratio[ii],delta_rel=z["error"][j,ii]/z["den"][j,ii],source=path))
    need(len(sampled)==45*26*3*2 and len(controls)==90*26*3,"secondary")
    savecsv("tables/E_A_linked.csv",sampled);savecsv("tables/E_secondary.csv",controls)
    savecsv("tables/E_allbar_increment.csv",ledger)
    if bad:savecsv("failures/E_examples.csv",bad)
    if empty:savecsv("failures/E_empty_cells.csv",empty)
    print(dict(empty_role_rows=len(empty),examples=len(bad),A=len(sampled),secondary=len(controls)))
if __name__=="__main__":
    if sys.argv[1]=="responses":responses()
    else:extra()
