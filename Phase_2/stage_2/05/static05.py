"""Development-only checks. W stencils, separate adjoints, separate actual equations."""
from records05 import *
from gate import *
from reference05 import anchors,direct,balance
import psutil,sys
from collections import defaultdict
T=OUT/"static"
FLOOR=np.array(CONFIG["relative_floor"]);TAU=np.array(CONFIG["signal_floor"])
def scaled(x,y,b):return norm(x-y)/max(norm(y),b)
def fd_ok(fine,coarse):
    return fine<=1e-5 and fine<=max(.8*coarse,1.e-7)
def stencil(values,d,h):
    if d==0:return tuple((-3*p+4*r-s)/(2*h) for p,r,s in zip(values[0],values[h],values[2*h]))
    return tuple((p-r)/(2*h) for p,r in zip(values[round(d+h,6)],values[round(d-h,6)]))
def dof(a,j,index):
    if j==1:return str(a.x["member_ids"][index])
    i=(a.f if j==0 else a.c)[index];return str(a.x["node_ids"][i//3])+"."+"XYZ"[i%3]
def run(methods,dst):
    start=time.perf_counter();guard=check04()
    totals=[];derivatives=[];dual=[];physics=[];arch=[];timing=[];solves=[];errors=[];metadata=[]
    for t,(tag,member) in enumerate(CONFIG["development"].items()):
        a=nominal_model(tag)
        arch.extend(anchors(a,member))
        masks={key:Mask(a,layout(a,key)) for key in ("full","sparse","u_only","force")}
        for k,mask in masks.items():
            for i,w in enumerate(mask.rows):
                metadata.append(dict(tag=tag,mask=k,row=i,channel=w[0],id=w[1],axis=w[2],unit=w[3],points=mask.points))
        for spec in ("C06","W+X"):
            healthy=direct(a,"H",{},spec)
            tau=np.maximum(TAU,.001*np.array([norm(z) for z in healthy]))
            for mi,mode in enumerate("MAG"):
                unit=a.vector({member:1})
                actual=direct(a,mode,{member:.1},spec)
                truthJ={};adj={};ref_masks={}
                grid=[0.,.0005,.001,.002,.1,.099,.101,.0995,.1005]
                refs={d:direct(a,mode,{member:d},spec) for d in grid}
                den=np.array([norm(p-v) for p,v in zip(actual,healthy)])
                for method in methods:
                    st=time.perf_counter()
                    key=dict(tag=tag,member=member,load=spec,mode=mode,method=method)
                    try:
                        prim={};ys={}
                        for d in grid:
                            sol=forward(a,mode,{member:d},spec,method)
                            ys[d]=sol.y
                            if d in (0.,.1):prim[d]=sol
                            if method=="FE":
                                b=balance(a,sol.y,sol.F,sol.k)
                                gap=[scaled(p,v,j) for p,v,j in zip(sol.y,refs[d],FLOOR)]
                                physics.append(dict(**key,d=d,**b,independent_max=max(gap),passed=max(b.values())<=1e-10 and max(gap)<=1e-12))
                            if d not in (0.,.1):solves.extend([dict(**key,d=d,**v) for v in sol.trace])
                        for d in (0.,.1):
                            y=prim[d];sel=dict(**key,d=d)
                            if d or mode=="M":
                                for j,q in enumerate(Q):
                                    b=refs[d][j];err=abs(y.y[j]-b);ix=int(np.argmax(err))
                                    totals.append(dict(**sel,state=mode if d else "H",q=q,n=len(b),den=norm(b),
                                        rel=scaled(y.y[j],b,FLOOR[j]),max_abs=err[ix],id=dof(a,j,ix),nonfinite=int((~np.isfinite(err)).sum()),
                                        residual=y.residual,status=y.status))
                            J=jvp(y,unit)
                            if method=="FE":truthJ[d]=J
                            stencils=refs if method=="FE" else ys
                            co,fi=[stencil(stencils,d,h) for h in CONFIG["stencils"]["steps"]]
                            for j,q in enumerate(Q):
                                g=truthJ[d][j];v=J[j];gs=norm(g);sz=norm(v);minimum=tau[j]/.1
                                coarse=scaled(co[j],v,minimum);fine=scaled(fi[j],v,minimum)
                                valid=fd_ok(fine,coarse)
                                near=min(sz,gs)<=1.e-12*minimum;strong=den[j]>tau[j]
                                diff=ys[.1][j]-ys[0][j]-(actual[j]-healthy[j])
                                c=None if near else np.clip((g@v)/(gs*sz),-1,1)
                                r=None if near else sz/gs
                                err=abs(fi[j]-v);idx=int(err.argmax())
                                derivatives.append(dict(**sel,q=q,n=len(v),norm_FE=gs,norm_method=sz,
                                    max_abs=err[idx],id=dof(a,j,idx),nonfinite=int((~np.isfinite(v)).sum()),coarse=coarse,
                                    fine=fine,passed=bool(valid),scaled_vs_FE=scaled(v,g,minimum),
                                    cos=c,ratio=r,near=bool(near),tau=tau[j],delta=den[j],strong=bool(strong),
                                    abs_delta_err=norm(diff),delta_rel=norm(diff)/den[j] if strong else None,
                                    usable=bool(valid and strong and not near),negative=bool(valid and strong and not near and c<0)))
                            for n,(keymask,mask) in enumerate(masks.items()):
                                rng=np.random.default_rng([CONFIG["seed"],t,mi,int(spec=="C06"),int(d*10),n])
                                z=rng.normal(size=len(mask.rows))/np.sqrt(len(mask.rows))
                                v=rng.uniform(0,1,a.m);v/=norm(v)
                                jv=jvp(y,v,mask);gz=vjp(y,z,mask)
                                left=jv@z;right=v@gz
                                e=abs(left-right)/max(abs(left),abs(right),1.)
                                pred=mask.apply(a,J)
                                k=(d,keymask)
                                if method=="FE":adj[k]=gz;ref_masks[k]=pred
                                index=a.members[member]
                                column=abs(pred@z-gz[index])/max(1.,abs(pred@z),abs(gz[index]))
                                # Apply each physical floor once per observable channel, in display units.
                                z0=mask.apply(a,healthy)
                                bounds=[]
                                for qi,q in enumerate(Q):
                                    select=np.array([r[0]==q for r in mask.rows])
                                    if select.any():
                                        bounds.append(max(TAU[qi]*max(mask.weights[select]),.001*norm(z0[select])))
                                floor=norm(bounds)/.1
                                ec,ef=[scaled(mask.apply(a,s),pred,floor) for s in (co,fi)]
                                dual.append(dict(**sel,mask=keymask,points=mask.points,channels=len(z),left=left,right=right,
                                      dual=e,rod_dual=column,passed=bool(max(e,column)<=1.e-8),
                                      jvp_vs_FE=scaled(pred,ref_masks[k],floor),vjp_vs_FE=scaled(gz,adj[k],1.e-12),
                                      grad_norm=norm(gz),mask_norm=norm(pred),mask_floor=floor,mask_coarse=ec,mask_fine=ef,
                                      mask_fd_ok=bool(fd_ok(ef,ec))))
                            solves.extend([dict(**sel,**v) for v in y.trace])
                    except Exception as exc:
                        errors.append(dict(**key,error=repr(exc)))
                        write(dst/"interruptions.json",errors)
                        raise
                    timing.append(dict(**key,seconds=time.perf_counter()-st,process_peak_MiB=psutil.Process().memory_info().peak_wset/2**20))
                print(tag,spec,mode,round(time.perf_counter()-start,2),flush=True)
    need(check04()==guard,"unexpected archive access")
    need(len(totals)==72*len(methods) and len(derivatives)==108*len(methods) and len(dual)==144*len(methods),"coverage")
    cases={"response":totals,"directions":derivatives,"duality":dual,"balance":physics,"anchors":arch,
           "runtime":timing,"solves":solves,"masks":metadata}
    bad=[]
    for name,rs in cases.items():
        write(dst/(name+".csv"),rs)
        for r in rs:
            if not r.get("passed",True) or not r.get("mask_fd_ok",True):bad.append(dict(table=name,**r))
    if bad:write(dst/"failures.csv",bad)
    summary=[]
    for method in methods:
        def pick(values):return [r for r in values if r["method"]==method]
        a,b,c=pick(totals),pick(derivatives),pick(dual)
        e=pick(solves)
        summary.append(dict(method=method,forward=len(a),worst_response=max(r["rel"] for r in a),
              FD=len(b),fail_FD=sum(not r["passed"] for r in b),worst_FD=max(r["fine"] for r in b),
              strong=sum(r["strong"] for r in b),strong_valid=sum(r["usable"] for r in b),
              negative=sum(r["negative"] for r in b),worst_tangent=max(r["scaled_vs_FE"] for r in b),
              observations=len(c),fail_dual=sum(not r["passed"] for r in c),fail_mask_fd=sum(not r["mask_fd_ok"] for r in c),
              worst_dual=max(max(r["dual"],r["rod_dual"]) for r in c),worst_grad=max(r["vjp_vs_FE"] for r in c),
              **{k:max([r["residual"] for r in e if r["stage"]==k] or [0]) if e else None for k in ("primal","tangent","adjoint")},
              corrected=sum(r["corrections"]>0 for r in e),seconds=sum(r["seconds"] for r in pick(timing))))
    write(dst/"summary.csv",summary)
    report=dict(seconds=time.perf_counter()-start,methods=methods,anchors=len(arch),anchor_max=max(r["relative"] for r in arch),
       balance=len(physics),physics_max=max(max(r[k] for k in ("fixed","force","moment","reaction","constitutive","equilibrium")) for r in physics),
       failures=len(bad),peak_MiB=psutil.Process().memory_info().peak_wset/2**20)
    write(dst/"summary.json",report)
    need(all(r["passed"] for r in arch+physics) and not summary[0]["fail_FD"] and not summary[0]["fail_dual"] and
         not summary[0]["fail_mask_fd"],"Exact FE criteria")
    print(report)
if __name__=="__main__":
    run(CONFIG["methods"],T)
