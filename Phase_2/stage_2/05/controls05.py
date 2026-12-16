"""Development regressions. All corrupted packets live in memory."""
from records05 import *
from gate import *
from loop05 import step,D,RULE,allowed_view
from scipy.sparse.linalg import norm as snorm
from static05 import scaled
C=OUT/"controls"
def frozen_records():
    """Only check the historical identifiers. Never run the optimizer or change selection."""
    parent=ROOT.parent/"03"
    locked=json.loads((ROOT.parent/"04/lock.json").read_bytes())
    plan=json.loads((parent/"plan.json").read_bytes())
    info=[]
    for network in ("0a","0b","1a","1b"):
        for seed in (11,29,47):
            key=f"{network}P_130_{seed}"
            ref=locked["selection"][key];p=parent/"runs"/key
            done=json.loads((p/"done.json").read_bytes())
            history=read(p/"history.csv")
            order=sha(parent/ref["order"])
            need(sha(parent/"plan.json")==locked["plan03"]==done["plan"] and
                 order==plan["orders"][ref["order"]] and ref["order"]==done["order"] and
                 int(history[-1]["beststep"])==ref["best"]==done["beststep"] and
                 int(history[-1]["step"])==ref["last"]==done["step"] and
                 sha(p/"weights.npz")==ref["sha"]==done["weights_sha"],"frozen record "+key)
            info.append(dict(run=key,views=done["parents"],selection=done["selection"],order=order,
                             history=sha(p/"history.csv"),best=ref["best"],weights=ref["sha"]))
    return info
def guardrails():
    t=RULE["tag"];a=nominal_model(t)
    public=load(D/"public.npz");secret=load(D/"private/truth.npz")
    commit=json.loads((D/"commit.json").read_bytes());need(commit["packet"]==sha(D/"public.npz"),"commit")
    stored=load(D/"predictions.npz")
    # Expose the adversarial stream only to this test harness.
    m=a.members[RULE["known_member"]];ends=a.x["connectivity"][m]
    delta=secret["actual_force"].ravel()-a.x[HD].ravel()
    implied=np.flatnonzero(norm(delta.reshape(-1,3),axis=1)>1e-8)
    recovered=delta.reshape(-1,3)[implied,2].sum()/(9.81*a.mass0[m])
    need(np.array_equal(np.sort(ends),implied) and abs(recovered-float(secret["theta"]))<1e-11,"leak positive control")
    mask=Mask(a,layout(a,"sparse"),baseline_visible=True)
    hidden=np.delete(np.concatenate([secret["A_D_"+q] for q in Q]),mask.slots)
    priv=dict(true_d=secret["theta"],damaged_gravity=a.P@a.vector({RULE["known_member"]:float(secret["theta"])}),
        damaged_F=secret["actual_force"],true_k=secret["actual_k"],true_K=(a.Bf.T@sp.diags(secret["actual_k"])@a.Bf).data,
        true_mass=secret["actual_mass"],true_M=a.mass_matrix(secret["actual_mass"]).data,center=secret["center"],
        neighborhood=np.flatnonzero(np.isin(a.i,ends)|np.isin(a.j,ends)),unobserved_A=hidden,
        B_truth=np.concatenate([secret["B_D_"+q] for q in Q]),
        target_scale=np.array([norm(secret["A_D_"+q]) for q in Q]),
        strong=np.array([norm(secret["A_D_"+q]-secret["A_H_"+q])>max(b,.001*norm(secret["A_H_"+q]))
                         for q,b in zip(Q,CONFIG["signal_floor"])]))
    tests=[];rng=np.random.default_rng(CONFIG["seed"])
    frozen=frozen_records()
    for method in RULE["methods"]:
        base,cache=step(a,public,method)
        need(all(np.array_equal(v,stored[method+"_"+k]) for k,v in cache.items()),"inference drift")
        for k,v in priv.items():
            for action in ("delete","replace","permute"):
                fake={**public,**priv}
                if action=="delete":del fake[k]
                elif action=="replace":fake[k]=np.full(np.shape(v),-1234.)
                else:
                    if np.size(v)<=1:continue
                    fake[k]=rng.permutation(np.ravel(v)).reshape(np.shape(v))
                    if np.array_equal(fake[k],v):
                        fake[k]=np.roll(v,1)
                        if np.array_equal(fake[k],v):continue
                view=allowed_view(fake)
                new,z=step(a,view,method)
                tests.append(dict(method=method,field=k,action=action,inputs=all(np.array_equal(view[i],public[i]) for i in public),
                   prediction=np.array_equal(z["y"],cache["y"]),jvp=np.array_equal(z["column"],cache["column"]),
                   gradient=np.array_equal(z["gradient"],cache["gradient"]),decision=new==base,
                   mask=z["mask"].item()==cache["mask"].item(),seed=CONFIG["model_seed"]))
        print("isolated",method,flush=True)
    need(all(all(r[k] for k in ("inputs","prediction","jvp","gradient","decision","mask")) for r in tests),"leak")
    write(C/"leakage.csv",tests)
    need(frozen_records()==frozen,"frozen training/selection changed")
    write(C/"frozen.csv",frozen)
    return dict(trials=len(tests),methods=len(RULE["methods"]),fields=len(priv),visible=len(mask.rows),unobserved=len(hidden),
        exposed_endpoints=a.x["node_ids"][implied],implied_d=recovered,true_d=float(secret["theta"]))
def check_layout():
    tag=next(iter(CONFIG["development"]));a=nominal_model(tag)
    member=CONFIG["development"][tag];raw=load(ROOT/"nominal"/(tag+".npz"))
    rng=np.random.default_rng(2505);n,m=a.n,a.m
    npmt=rng.permutation(n);mpmt=rng.permutation(m);inverse=np.argsort(npmt)
    # Independently permute storage and relabel physical entities.
    names={v:"n"+str(9100+i) for i,v in enumerate(a.x["node_ids"][npmt])}
    rods={v:"e"+str(11000+i) for i,v in enumerate(a.x["member_ids"][mpmt])}
    x={k:a.x[k] for k in FIELDS}
    for k in ["xyz_m","ball_mass_kg","other_mass_kg"]+LOADS:x[k]=x[k][npmt]
    for k in ("member_role","length_m","area_m2","E_Pa","density_kg_m3"):x[k]=x[k][mpmt]
    x["node_ids"]=np.array([names[v] for v in a.x["node_ids"][npmt]])
    x["member_ids"]=np.array([rods[v] for v in a.x["member_ids"][mpmt]])
    x["connectivity"]=inverse[x["connectivity"][mpmt]]
    for k in ("free","fixed"):x[k]=np.sort(3*inverse[x[k]//3]+x[k]%3)
    b=Model(tag+"_permuted",x)
    checks=[];bad=[]
    def reject(name,fn):
        try:fn()
        except (ValueError,ArithmeticError) as exc:bad.append(dict(test=name,passed=True,evidence=str(exc)));return
        raise AssertionError(name)
    sensors=layout(a,"full");perm=rng.permutation(len(sensors))
    new=[(q,(rods if q=="N" else names)[i],axis,u) for q,i,axis,u in sensors]
    mask=Mask(a,sensors);other=Mask(b,[new[j] for j in perm])
    z=rng.normal(size=len(sensors))/np.sqrt(len(sensors));v=rng.random(m)
    for method in ("FE","0a","0b","1a","1b","Classic20","Arm2_20"):
        p=forward(a,"G",{member:.1},"C06",method)
        p2=forward(b,"G",{rods[member]:.1},"C06",method)
        tests=[("forward",observe(p2,other),observe(p,mask)[perm]),
               ("jvp",jvp(p2,v[mpmt],other),jvp(p,v,mask)[perm]),
               ("vjp",vjp(p2,z[perm],other),vjp(p,z,mask)[mpmt])]
        for name,y,ref in tests:
            e=scaled(y,ref,1.e-12)
            checks.append(dict(method=method,op=name,rel=e,passed=e<1e-8))
    p=forward(a,"G",{member:.1},"C06")
    si=Mask(a,[(q,i,d,"m" if q=="u" else "N") for q,i,d,u in sensors])
    conv=observe(p,mask)-observe(p,si)*mask.weights
    eq=norm(vjp(p,z,mask)-vjp(p,z*mask.weights,si))
    need(norm(conv)<1e-12 and eq<1e-10,"display units")
    sparse=Mask(a,layout(a,"sparse"),np.eye(36)*1e-8)
    noisy=observe(p,sparse,noise_seed=435)
    need(np.array_equal(noisy,observe(p,sparse,noise_seed=435)) and norm(noisy-observe(p,sparse))>0,"noise")
    for k,val in [("units",np.array("mm,kN,kg,MPa")),("xyz_m",raw["xyz_m"]*1e3),
                  ("fixed",raw["fixed"][1:]),("member_ids",raw["member_ids"][::-1]),
                  ("free",raw["free"][:-1]),("connectivity",raw["connectivity"][::-1]),("tag",np.array("dev_C1_S5_01")),
                  ("E_Pa",raw["E_Pa"]*.99),("area_m2",raw["area_m2"]*.9)]:
        reject("wrong_"+k,lambda:nominal_model(tag,{**raw,k:val}))
    reject("injected_force",lambda:nominal_model(tag,{**raw,"G3__F":np.zeros(n*3)}))
    reject("unobserved_in_step",lambda:step(a,dict(hidden=1),"FE"))
    reject("missing_sensor",lambda:vjp(p,z[:-1],mask))
    reject("invalid_units",lambda:Mask(a,[("N",member,"axial","mm")]))
    reject("duplicate_rows",lambda:Mask(a,[sensors[1]]*2))
    reject("mask_support",lambda:Mask(a,[("u",sensors[-1][1],sensors[-1][2],"mm")]))
    reject("wrong_model",lambda:observe(p,other))
    reject("invalid_noise",lambda:Mask(a,sensors[:2],-np.eye(2)))
    reject("forbidden_baseline",lambda:observe(p,mask,baseline=forward(a,"H",{},"C06")))
    reject("baseline_load",lambda:observe(p,Mask(a,sensors,baseline_visible=True),baseline=forward(a,"H",{},"W+X")))
    # Reproduce the reviewed sparse case without exposing its true damage level.
    fixture=nominal_model(RULE["tag"])
    rows=layout(fixture,"sparse")
    h=forward(fixture,"H",{},"C06")
    g=forward(fixture,"G",{RULE["known_member"]:.05},"C06")
    for name,value in (("string_false","False"),("string_zero","0"),("nan",float("nan")),
                       ("integer_zero",0),("integer_one",1),("none",None),("array",np.array(True))):
        reject("baseline_"+name,lambda:Mask(fixture,rows,baseline_visible=value))
    allowed=Mask(fixture,rows,baseline_visible=True)
    denied=Mask(fixture,rows,baseline_visible=False)
    reject("baseline_false",lambda:observe(g,denied,baseline=h))
    need(denied.key==Mask(fixture,rows).key==Mask(fixture,rows,baseline_visible=np.bool_(False)).key and
         allowed.key==Mask(fixture,rows,baseline_visible=np.bool_(True)).key!=denied.key,"boolean digest")
    residual=observe(g,allowed,baseline=h)-(observe(g,denied)-observe(h,denied))
    need(np.array_equal(residual,np.zeros(36)),"authorized increment")
    bad.append(dict(test="baseline_true",passed=True,evidence=float(norm(residual))))
    reject("nonfinite_observation",lambda:vjp(p,z*np.nan,mask))
    reject("nonfinite_theta",lambda:forward(a,"M",{member:np.inf},"C06"))
    reject("nonfinite_load",lambda:forward(a,"M",{},dict(D=np.nan)))
    reject("ambiguous_healthy",lambda:jvp(forward(a,"H",{},"C06"),v))
    reject("test_parent",lambda:nominal_model("test_C1_S5_01"))
    left=jvp(p,v,mask)@z;wrong=v@vjp(p,np.roll(z,1),mask)
    err=abs(left-wrong)/max(abs(left),abs(wrong),1.)
    need(err>1e-8,"transposed mask error not detected")
    bad.append(dict(test="wrong_scatter",passed=True,evidence=err))
    write(C/"guards.csv",bad);write(C/"permutation.csv",checks)
    need(all(r["passed"] for r in checks),"permutation")
    return dict(guards=len(bad),permutations=len(checks),max_perm=max(r["rel"] for r in checks),
                display_error=norm(conv),display_grad_error=eq,noise=norm(noisy-observe(p,sparse)),wrong_transpose=err)
def physical():
    out=[];fail=[]
    for tag,member in CONFIG["development"].items():
        a=nominal_model(tag);unit=a.vector({member:1})
        for spec in ("C06","W+X"):
            for mode in "MAG":
                y=forward(a,mode,{member:.1},spec)
                dK,dM,df=y.matrix_jvp(unit)
                dk,dm,_=y.material_jvp(unit);u,n,r=y.jvp(unit)
                h=.0005;plus,minus=[forward(a,mode,{member:.1+e},spec) for e in (h,-h)]
                t=(plus.K-minus.K)*(.5/h);s=(plus.M-minus.M)*(.5/h)
                b=plus.F-minus.F
                errors=dict(k=snorm(dK-t)/max(snorm(dK),1.),mass=snorm(dM-s)/max(snorm(dM),1.),
                    load=scaled(b/(2*h),df,1.),balance=norm(y.K@u+dK@y.y[0]-df[a.f])/max(norm(dK@y.y[0]),norm(df[a.f]),1.),
                    direct=scaled(n,y.k*(a.Bf@u)+dk*(a.Bf@y.y[0]),1.e-6),reaction=scaled(r,a.Bc.T@n-df[a.c],1.))
                out.append(dict(tag=tag,member=member,mode=mode,load_name=spec,**errors,
                       dM=snorm(dM),dK=snorm(dK),dF=norm(df),passed=max(errors.values())<=1.e-8))
        y=forward(a,"G",{member:.1},"C06");du,dn,dr=y.jvp(unit)
        dK,dM,df=y.matrix_jvp(unit)
        fixedbar=np.where(np.asarray(abs(a.P[a.c]).sum(0)).ravel()>0)[0][0]
        m2=str(a.x["member_ids"][fixedbar])
        p=forward(a,"G",{m2:.1},"C06");u,n,r=p.jvp({m2:1})
        wind=forward(a,"G",{member:.1},"W+X")
        uw=wind.jvp(unit)[0]
        bad_wind=wind.lu.solve(df[a.f]-dK@wind.y[0])
        for code,gap in [("omit_F_prime",scaled(y.lu.solve(-dK@y.y[0]),du,1e-6)),
               ("omit_K_prime",scaled(y.lu.solve(df[a.f]),du,1e-6)),
               ("omit_direct_N",scaled(y.k*(a.Bf@du),dn,10.)),
               ("omit_mass",snorm(dM)/max(1.,snorm(dM))),("omit_Fc_prime",scaled(a.Bc.T@n,r,1.)),
               ("gravity_in_pure_wind",scaled(bad_wind,uw,1.e-6))]:
            fail.append(dict(tag=tag,test=code,member=m2 if code=="omit_Fc_prime" else member,error=gap,detected=gap>1e-5))
    write(C/"material.csv",out);write(C/"omissions.csv",fail)
    need(all(r["passed"] for r in out) and all(r["detected"] for r in fail),"matrix or omission")
    return dict(matrices=len(out),omissions=len(fail))
if __name__=="__main__":
    start=time.perf_counter();guard=check04()
    result={**physical(),**check_layout(),**guardrails()}
    need(guard==check04(),"access")
    result["seconds"]=time.perf_counter()-start
    write(C/"summary.json",result);print(result)
