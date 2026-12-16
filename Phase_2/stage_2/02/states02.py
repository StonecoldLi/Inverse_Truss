"""Geometry-preserving damage and support variants. Independent SI checks for every state."""
from batch02 import *
from Phase_2.src.p2_apdl import records
from Phase_2.src.p2_mechanics import supports
from Phase_2.src.p2_schema import load_space
from scipy import sparse
from copy import deepcopy

def state_model(h,ids,d,mode):
    need(mode in ("M","A","G") and len(ids)==len(set(ids)) in (1,3) and 0<d<1,"damage")
    j=np.array([h["member_ids"].index(i) for i in ids])
    coeff=np.ones(len(h["L"]))
    coeff[j]-=d
    E=h["E0"]*coeff if mode=="M" else h["E0"]
    A=h["A0"] if mode=="M" else h["A0"]*coeff
    z=dict(h,mode=mode,E=E,A=A,Amass=A,Aweight=A if mode=="G" else h["A0"],
        member=ids[0] if len(ids)==1 else None,target=int(j[0]) if len(ids)==1 else None,
        d=d,axial_stiffness=E*A/h["L"],mass=h["rho"]*A*h["L"],timings=dict(h["timings"]))
    # Rebuild all stiffness tiles from the effective section. No reuse of healthy responses.
    z["K"]=fe._stiffness(z)
    z["M"]=fe._mass(z)
    z["K"].eliminate_zeros()
    z["M"].eliminate_zeros()
    # A symmetry is applicable only when the affected set is invariant.
    hits={tuple(sorted(e)) for e in z["edges"][j]}
    z["symmetries"]=[(p,a,b) for p,a,b in h["symmetries"] if
                      {tuple(sorted(e)) for e in p[z["edges"][j]]}==hits]
    weight=np.zeros_like(h["xyz"])
    mass=z["rho"]*z["Aweight"]*z["L"]
    np.add.at(weight[:,2],z["edges"].ravel(),np.repeat(mass*(-9.81)*.5,2))
    z["parts"]=dict(h["parts"],D=dict(h["parts"]["D"],bare_member_weight=weight.ravel()))
    z["forces"]=dict(h["forces"],D=sum(z["parts"]["D"].values()))
    return z

def weight_delta(h,ids,d):
    v=np.zeros(h["xyz"].size)
    for key in ids:
        j=h["member_ids"].index(key)
        v[3*h["edges"][j]+2]+=d*9.81*h["nominal_mass"][j]/2
    return v

def verify_state(m,h,ids,d,mode):
    # Derive nominal properties from original endpoints, not from the generated damage label.
    i,j=m["edges"].T
    xyz=m["xyz"]
    length=np.sqrt(((xyz[i]-xyz[j])**2).sum(1))
    web=np.asarray(m["roles"])=="web"
    diameter=np.where(web,.114,.159)
    wall=np.where(web,.004,.006)
    A=np.pi/4*(diameter**2-(diameter-2*wall)**2)
    E=np.full(len(i),206.e9)
    targets=np.isin(m["member_ids"],ids)
    need(int(targets.sum())==len(ids),"unknown_member")
    A0=A.copy()
    if mode=="M": E[targets]*=1.-d
    if mode in ("A","G"): A[targets]*=1.-d
    w=A if mode=="G" else A0
    need(all(np.array_equal(m[key],v) for key,v in (("A",A),("E",E),("L",length),("Amass",A),
           ("Aweight",w),("mass",7850.*A*length))) and np.all(m["ball_mass"]==5) and
           np.all(m["other_mass"]==2),"effective_properties")
    Bm=m["B"]
    K=Bm.T@sparse.diags(E*A/length)@Bm
    kerr=sparse.linalg.norm(m["K"]-K)/sparse.linalg.norm(K)
    ksym=fe.kin._symmetry(m["K"])[1]
    msum=float(np.sum(m["mass"])+len(xyz)*7)
    rigid=np.tile(np.eye(3),(len(xyz),1))
    mass_q=rigid.T@(m["M"]@rigid)
    merr=float(abs(mass_q-np.eye(3)*msum).max()/msum)
    # Verify every diagonal and every incident mass coupling including locked DOFs.
    mass=m["mass"]
    diagonal=7+np.bincount(np.r_[i,j],np.tile(mass/3,2),minlength=len(xyz))
    M=m["M"]
    deltaM=abs(M.diagonal()-np.repeat(diagonal,3)).max()
    for a in range(3):
        deltaM=max(deltaM,abs(M[3*i+a,3*j+a].A1-mass/6).max())
    need(M.nnz==3*(len(xyz)+2*len(i)) and (M-M.T).nnz==0,"mass_pattern")
    force=h["forces"]["D"]+(weight_delta(h,ids,d) if mode=="G" else 0.)
    ferr=rel(m["forces"]["D"],force)
    need(max(kerr,ksym,merr,deltaM,ferr)<=1e-10 and
         np.array_equal(m["forces"]["W+X"],h["forces"]["W+X"]),"state_physics")
    return dict(mass_kg=msum,rod_kg=float(mass.sum()),joint_kg=len(xyz)*7,
         weight_N=float(np.sum(m["parts"]["D"]["bare_member_weight"][2::3])),
         mass_XYZ_kg=np.diag(mass_q).tolist(),mass_rel=merr,mass_entry_abs_kg=deltaM,
         weight_rel=ferr,K_sym=ksym,K_BDB_rel=kerr,min_stiffness_fraction=1-d,
         fixed=len(m["fixed"]),free=len(m["free"]))

def support_variant(h,r,s,node):
    v=deepcopy(r)
    idx=h["node_ids"].index(node)
    v["supports"].append(dict(node_id=node,dofs=["Z"],z_m=float(h["xyz"][idx,2])))
    c=np.sort(np.append(h["fixed"],3*idx+2))
    need(len(set(c))==len(c) and set(np.setdiff1d(c,h["fixed"]))=={3*idx+2},"extra_constraint")
    mask=np.zeros_like(h["xyz"],dtype=bool)
    for item in v["supports"]:
        for axis in item["dofs"]:mask[h["node_ids"].index(item["node_id"]),"XYZ".index(axis)]=True
    need(np.array_equal(np.flatnonzero(mask),c),"support_component_order")
    cells={(p["layer"],p["i"],p["j"]):h["node_ids"].index(p["id"]) for p in v["node_grid"]}
    m=dict(h,fixed=c,free=np.flatnonzero(~mask),timings=dict(h["timings"]))
    m["symmetries"]=supports._symmetries(m,cells,mask,s["m"],s["n"])
    return v,m

def windcheck(m):
    xyz=m["xyz"]
    rows=[]
    for axis in "XY":
        a,b=m["forces"]["W+"+axis],m["forces"]["W-"+axis]
        for label,actual in (("suction",(a+b)*.5),("horizontal",(a-b)*.5)):
            y=m["parts"]["W+"+axis][label].reshape(-1,3)
            delta=actual.reshape(-1,3)-y
            S=np.linalg.norm(y,axis=1).sum()
            row=dict(axis=axis,part=label,nodal=rel(actual,y.ravel()),
                resultant=np.linalg.norm(delta.sum(0))/max(S,1.),
                moment=np.linalg.norm(np.cross(xyz,delta).sum(0))/max(S*m["Lchar"],1.))
            need(max(row["nodal"],row["resultant"],row["moment"])<=1e-10 and S>0,"wind_partition")
            need(rel((a-a)*.5,m["parts"]["W+"+axis]["suction"])>1.e-10,"false_sign_not_detected")
            rows.append(row)
    return rows

def new_load(m,node):
    k=m["node_ids"].index(node)
    F=np.zeros(m["xyz"].size)
    F[3*k+2]=-1000.
    free=np.zeros(len(F),bool)
    free[m["free"]]=True
    full=np.column_stack([m["forces"][b] for b in B])
    z=load_space.analyze_projection(full,free,F,independent_source=True,max_columns=8)
    need(z["decision"]=="novel" and z["eta"]>=.30 and z["eta_raw"]>=.30,"novel_projection")
    return F,dict(node_id=node,axis="Z",value_N=-1000.,**z)

def all_loads(m):
    F={b:m["forces"][b] for b in B}
    F["C06"]=sum(records.components(m).values())
    return F

def unique(F,m):
    # symmetric relative L2 for all 435 pairs; count only alternative force fields, not coefficient names.
    keys=list(F)
    ii,jj=np.triu_indices(30,1)
    out={}
    for name,indices in (("full",slice(None)),("free",m["free"])):
        x=np.stack([a[indices] for a in F.values()])
        norms=np.linalg.norm(x,axis=1)
        dist=np.linalg.norm(x[ii]-x[jj],axis=1)/np.maximum(1.,np.maximum(norms[ii],norms[jj]))
        need(len(dist)==435 and np.isfinite(dist).all(),"pairwise")
        near=np.flatnonzero(dist<=1e-8)
        k=dist.argmin()
        out.update({name+"_exact":int(np.sum(dist==0)),name+"_near":len(near),name+"_min":float(dist[k]),
                    name+"_nearest":[keys[ii[k]],keys[jj[k]]],name+"_pairs":[[keys[ii[z]],keys[jj[z]]] for z in near]})
    return out
