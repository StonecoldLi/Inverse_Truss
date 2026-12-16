"""FP64 truss interface. No target reader. Component order is free u, all N, fixed R."""
from records05 import ROOT,CONFIG,need,sha,load,json,np
from dataclasses import dataclass
from types import MappingProxyType
import hashlib
from scipy import sparse as sp
from scipy.sparse.linalg import splu,cg
from numpy.linalg import norm
BASES=("D","Lr","W+X","W-X","W+Y","W-Y","S_half","S_full")
HD="H__direct_combo__C06_F"
LOADS=[f"H__basis__{b}_F" for b in BASES]+[HD]
FIELDS="xyz_m connectivity node_ids member_ids member_role fixed free area_m2 E_Pa density_kg_m3 length_m ball_mass_kg other_mass_kg gravity_m_s2".split()+LOADS
Q="uNR"
def vec(a,n):
    x=np.asarray(a,dtype=np.float64)
    need(x.shape==(n,) and np.isfinite(x).all(),"shape or nonfinite")
    return x
def digest(*values):
    h=hashlib.sha256()
    for v in values:
        v=np.ascontiguousarray(v)
        h.update(str((v.dtype,v.shape)).encode());h.update(v.tobytes())
    return h.hexdigest()
def immutable(a):
    a=np.asarray(a).copy();a.flags.writeable=False;return a
def nominal_model(tag,packet=None):
    """Load a signed SI fixture or check a supplied packet against its declared layout."""
    base=ROOT/"nominal"
    manifest=json.loads((base/"manifest.json").read_bytes())
    need(tag in manifest,"unregistered nominal model")
    p=base/(tag+".npz");need(sha(p)==manifest[tag]["sha"],"nominal digest")
    x=load(p)
    if packet is not None:
        need(set(packet)==set(x),"missing or forbidden input")
        for k,v in x.items():
            w=np.asarray(packet[k])
            need(w.dtype==v.dtype and np.array_equal(v,w),"nominal mismatch "+k)
    need(str(x.pop("tag"))==tag and str(x.pop("units"))=="m,N,kg,Pa","units or tag")
    return Model(tag,x)
class Model:
    def __init__(self,tag,fields):
        need(set(fields)==set(FIELDS),"nominal schema")
        a={k:immutable(fields[k]) for k in FIELDS}
        for k,v in a.items():
            if v.dtype.kind not in "US":need(np.isfinite(v).all(),"nonfinite "+k)
        self.tag=tag;self.key=digest(tag,*[a[k] for k in FIELDS])
        self.nodes={str(k):i for i,k in enumerate(a["node_ids"])}
        self.members={str(k):i for i,k in enumerate(a["member_ids"])}
        n=len(self.nodes);m=len(self.members);self.m=m;self.n=n
        need(n==len(a["node_ids"]) and m==len(a["member_ids"]),"duplicate id")
        self.f,self.c=a["free"],a["fixed"]
        need(np.array_equal(np.sort(np.r_[self.f,self.c]),np.arange(3*n)),"support partition")
        ij=a["connectivity"];need(ij.shape==(m,2) and ij.min()>=0 and ij.max()<n,"connectivity")
        self.i,self.j=i,j=ij.T
        diff=a["xyz_m"][j]-a["xyz_m"][i];L=a["length_m"]
        need((L>0).all() and np.allclose(norm(diff,axis=1),L,atol=1e-12,rtol=0),"length")
        for k in ("area_m2","E_Pa","density_kg_m3"):
            need(a[k].shape==(m,) and (a[k]>0).all(),"positive "+k)
        need(all(a[k].shape==(n,3) for k in LOADS),"load rows")
        a["H__E"]=a["E_Pa"];a["H__A"]=a["area_m2"]
        self.x=MappingProxyType(a)
        self.k0=immutable(a["E_Pa"]*a["area_m2"]/L)
        self.mass0=immutable(a["density_kg_m3"]*a["area_m2"]*L)
        self.joint=immutable(a["ball_mass_kg"]+a["other_mass_kg"])
        e=diff/L[:,None];ix=(3*ij[:,:,None]+np.arange(3)).reshape(m,6)
        self.B=sp.csr_matrix((np.c_[-e,e].ravel(),ix.ravel(),np.arange(0,6*m+1,6)),shape=(m,3*n))
        self.Bf=self.B[:,self.f];self.Bc=self.B[:,self.c]
        dload=-.5*self.mass0[:,None]*np.tile(a["gravity_m_s2"],2)
        self.P=sp.csr_matrix((dload.ravel(),ix.ravel(),np.arange(0,6*m+1,6)),shape=(m,3*n)).T.tocsr()
    def mass_matrix(self,mass,joints=True):
        i,j=self.i,self.j
        z=sp.coo_matrix((np.r_[2*mass,2*mass,mass,mass]/6,(np.r_[i,j,i,j],np.r_[i,j,j,i])),
                         shape=(self.n,self.n)).tocsr()
        if joints:z=z+sp.diags(self.joint)
        return sp.kron(z,sp.eye(3),format="csr")
    def vector(self,values):
        if not isinstance(values,dict):return vec(values,self.m).copy()
        v=np.zeros(self.m);seen=set()
        for name,d in values.items():
            name=str(name);need(name in self.members and name not in seen,"unknown or repeated rod")
            v[self.members[name]]=float(d);seen.add(name)
        return vec(v,self.m)
    def load(self,spec):
        if isinstance(spec,str):
            if spec=="C06":return self.x[HD].ravel().copy(),1.
            need(spec in BASES,"unknown load")
            return self.x["H__basis__"+spec+"_F"].ravel().copy(),float(spec=="D")
        if isinstance(spec,tuple) and len(spec)==4 and spec[0]=="point":
            _,node,axis,newtons=spec
            need(str(node) in self.nodes and axis in ("X","Y","Z") and np.isfinite(newtons),"point load")
            f=np.zeros(3*self.n);f[3*self.nodes[str(node)]+"XYZ".index(axis)]=newtons
            return f,0.
        need(isinstance(spec,dict) and bool(spec) and set(spec)<=set(BASES),"unregistered load")
        w=vec([spec.get(b,0.) for b in BASES],8)
        return sum(c*self.x[k].ravel() for c,k in zip(w,LOADS)),float(w[0])

def forward(model,mechanism,damage,load_spec,method="FE",seed=11):
    return Solution(model,mechanism,damage,load_spec,method,seed)

class Solution:
    def __init__(self,a,mode,damage,load_spec,method,seed):
        d=a.vector(damage)
        need(mode in ("H","M","A","G") and np.all((0<=d)&(d<1)) and (mode!="H" or not d.any()),"mechanism or severity")
        need(method in CONFIG["methods"] and seed in (11,29,47),"method/seed")
        self.a=a;self.mode=mode;self.method=method;self.seed=seed;self.d=immutable(d)
        self.k=immutable(a.k0*(1-d))
        self.mass=immutable(a.mass0*(1-d) if mode in ("A","G") else a.mass0)
        self.M=a.mass_matrix(self.mass)
        self.K=(a.Bf.T@sp.diags(self.k)@a.Bf).tocsr()
        base,alpha=a.load(load_spec);self.alpha=alpha if mode=="G" else 0.
        self.nominal_F=immutable(base)
        self.F=immutable(base+self.alpha*(a.P@d))
        self.key=digest(a.key,mode,d,self.F,self.alpha,method,seed,"FP64")
        self.trace=[];self.arm=None;self.lu=None;self.tol=None
        if method=="FE":
            self.lu=splu(self.K.tocsc())
        elif method.endswith(("_tol","_tight")):
            self.tol=CONFIG["pcg"][method.split("_")[-1]]
            self.pre=sp.diags(1/self.K.diagonal()).tocsr()
        else:
            from arms import build
            self.arm=build(a.x,self.k,self.F,method,seed)
        if self.arm is not None:
            y=self.arm.y
            self.status=self.arm.status
        else:
            initial=None
            if method.startswith("Arm2"):
                from arms import build
                initial=build(a.x,self.k,self.F,"0b",seed).y[0]
            u=self._solve(self.F[a.f],"primal",initial)
            N=self.k*(a.Bf@u)
            y=(u,N,a.Bc.T@N-self.F[a.c])
            self.status="converged"
        self.y=tuple(immutable(vec(v,n)) for v,n in zip(y,(len(a.f),a.m,len(a.c))))
        self.residual=norm(self.K@self.y[0]-self.F[a.f])/max(norm(self.F[a.f]),1e-12)
        need(np.isfinite(self.residual),"equilibrium")
    def _solve(self,rhs,stage,x0=None):
        count=[0]
        def tick(_):count[0]+=1
        if self.lu is not None:
            result=self.lu.solve(rhs,trans="T" if stage=="adjoint" else "N")
            info=0;tol=1.e-10
        else:
            tol=self.tol
            result,info=cg(self.K,rhs,x0=x0,M=self.pre,rtol=tol,atol=0.,maxiter=CONFIG["pcg"]["maxiter"],callback=tick)
        scale=max(norm(rhs),1.e-12)
        e=first=norm(self.K@result-rhs)/scale
        # Recursive CG stopping can disagree with the explicitly formed residual.
        # Correct within the same iteration budget, and keep the original discrepancy.
        corrections=0
        while self.lu is None and info==0 and e>tol and corrections<3 and count[0]<CONFIG["pcg"]["maxiter"]:
            delta,info=cg(self.K,rhs-self.K@result,M=self.pre,rtol=0.,atol=.1*tol*scale,
                          maxiter=CONFIG["pcg"]["maxiter"]-count[0],callback=tick)
            result+=delta;corrections+=1;e=norm(self.K@result-rhs)/scale
        self.trace.append(dict(stage=stage,steps=count[0],residual=float(e),limit=tol,info=int(info),
                               first=float(first),corrections=corrections))
        if info!=0 or not e<=tol:raise ArithmeticError(str(self.trace[-1]))
        return result
    def material_jvp(self,v):
        a=self.a;v=a.vector(v);need(self.mode!="H","choose M, A or G at zero for a tangent")
        dk=-a.k0*v
        dm=-a.mass0*v if self.mode in ("A","G") else np.zeros(a.m)
        return dk,dm,self.alpha*(a.P@v)
    def matrix_jvp(self,v):
        a=self.a;dk,dm,df=self.material_jvp(v)
        return (a.Bf.T@sp.diags(dk)@a.Bf).tocsr(),a.mass_matrix(dm,False),df
    def jvp(self,v,mask=None):
        a=self.a;dk,_,df=self.material_jvp(v)
        if self.arm is not None:out=self.arm.jvp(dk,df)
        else:
            direct=dk*(a.Bf@self.y[0])
            u=self._solve(df[a.f]-a.Bf.T@direct,"tangent")
            N=direct+self.k*(a.Bf@u)
            out=(u,N,a.Bc.T@N-df[a.c])
        need(all(np.isfinite(r).all() for r in out),"nonfinite JVP")
        return out if mask is None else mask.apply(a,out)
    def vjp(self,z,mask=None):
        a=self.a;need(self.mode!="H","choose a mechanism at zero")
        if mask is not None:z=mask.transpose(a,z)
        need(len(z)==3,"three cotangents")
        z=tuple(vec(w,len(y)) for w,y in zip(z,self.y))
        if self.arm is not None:gk,gF=self.arm.vjp(z)
        else:
            weight=z[1]+a.Bc@z[2]
            lam=self._solve(z[0]+a.Bf.T@(self.k*weight),"adjoint")
            gk=(a.Bf@self.y[0])*(weight-a.Bf@lam)
            gF=np.zeros_like(self.F);gF[a.f]=lam;gF[a.c]=-z[2]
        return vec(-a.k0*gk+self.alpha*(a.P.T@gF),a.m)

def jvp(solution,direction,mask=None):return solution.jvp(direction,mask)
def vjp(solution,cotangent,mask=None):return solution.vjp(cotangent,mask)

UNITS={"u":{"m":1.,"mm":1000.},"N":{"N":1.,"kN":.001},"R":{"N":1.,"kN":.001}}
class Mask:
    """Sensor records are (u/N/R, physical ID, X/Y/Z/axial, display unit)."""
    def __init__(self,a,sensors,covariance=None,baseline_visible=False):
        need(type(baseline_visible) in (bool, np.bool_), "baseline_visible must be a boolean")
        self.model=a.key;self.rows=tuple(tuple(r) for r in sensors)
        need(self.rows and len(set(self.rows))==len(self.rows),"empty or duplicate sensors")
        self.points=len({("member" if q=="N" else "node",str(i)) for q,i,axis,unit in self.rows})
        loc=[{int(j):i for i,j in enumerate(arr)} for arr in (a.f,np.arange(a.m),a.c)]
        offsets=np.cumsum([0,len(a.f),a.m]);slots=[];weights=[]
        for q,key,axis,unit in self.rows:
            need(q in UNITS and unit in UNITS[q],"observation unit")
            key=str(key);pos=Q.index(q)
            if q=="N":
                need(axis=="axial" and key in a.members,"axial ID");idx=a.members[key]
            else:
                need(axis in ("X","Y","Z") and key in a.nodes,"point or direction")
                idx=3*a.nodes[key]+"XYZ".index(axis)
            need(idx in loc[pos],"support mismatch")
            slots.append(offsets[pos]+loc[pos][idx]);weights.append(UNITS[q][unit])
        need(len(set(slots))==len(slots),"duplicate component")
        self.slots=immutable(slots);self.weights=immutable(weights)
        self._visible=bool(baseline_visible);self.cov=None
        if covariance is not None:
            c=np.asarray(covariance,dtype=float)
            need(c.shape==(len(slots),)*2 and np.isfinite(c).all() and np.allclose(c,c.T,atol=1e-14,rtol=0)
                 and np.linalg.eigvalsh(c).min()>=0,"invalid covariance")
            self.cov=immutable(c)
        self.key=digest(a.key,str(self.rows),self.visible,self.cov if self.cov is not None else "no noise")
    @property
    def visible(self):
        return self._visible
    def apply(self,a,y):
        need(self.model==a.key and len(y)==3,"mask/model")
        sizes=(len(a.f),a.m,len(a.c))
        return np.concatenate([vec(i,n) for i,n in zip(y,sizes)])[self.slots]*self.weights
    def transpose(self,a,z):
        need(self.model==a.key,"mask/model")
        y=np.zeros(3*a.n+a.m);y[self.slots]=vec(z,len(self.rows))*self.weights
        return tuple(np.split(y,[len(a.f),len(a.f)+a.m]))
def observe(solution,mask,*,noise_seed=None,baseline=None):
    y=mask.apply(solution.a,solution.y)
    if baseline is not None:
        need(mask.visible is True and not baseline.d.any() and baseline.a.key==solution.a.key and
             baseline.method==solution.method and baseline.seed==solution.seed and
             np.array_equal(baseline.F,solution.nominal_F),"baseline visibility/load")
        y-=mask.apply(solution.a,baseline.y)
    if noise_seed is not None:
        need(mask.cov is not None,"missing covariance")
        y+=np.random.default_rng(noise_seed).multivariate_normal(np.zeros(len(y)),mask.cov)
    return y
def layout(a,kind):
    def subset(z,n):return z[np.linspace(0,len(z)-1,min(n,len(z)),dtype=int)]
    def nodes(q,ix):
        return [(q,str(a.x["node_ids"][j//3]),"XYZ"[j%3],"mm" if q=="u" else "kN") for j in ix]
    def bars(ix):return [("N",str(a.x["member_ids"][j]),"axial","kN") for j in ix]
    if kind=="full":return nodes("u",a.f)+bars(np.arange(a.m))+nodes("R",a.c)
    if kind=="sparse":
        return nodes("u",subset(a.f[a.f%3==2],16))+bars(subset(np.arange(a.m),16))+nodes("R",subset(a.c,4))
    if kind=="u_only":return nodes("u",subset(a.f[a.f%3==2],5))
    if kind=="force":return bars(subset(np.arange(a.m),7))+nodes("R",subset(a.c,3))
    raise ValueError("mask type")
