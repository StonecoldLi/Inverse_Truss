"""S2-02/1.0.0. Only public nominal arrays, fixed calibration and one allowed observation."""
import numpy as np
import hashlib, math
from collections import Counter
import threshold as mc

VERSION="S2-02/1.0.0"
assert mc.VERSION=="S2-01/A0/1.0.0"
METHODS=("A0","Class2","Class4")
Z=("nominal","paired","joint")
LEVELS=np.array([.10,.25,.50,.80])

def model(spec,method,roles):
    v=mc.prepare(spec,"main" if method=="paired" else "declared","raw")
    v["method"]=method
    v["binding"]=v["model_id"]
    if method in METHODS[1:]:
        c=Counter(roles)
        assert set(c)=={"upper_chord","lower_chord","web"} and len(roles)==v["m"]
        v["prior"]=np.log(np.array([1/(3*c[k]) for k in roles]))
        v["coef"]=LEVELS[:,None]/(1-LEVELS[:,None]*v["rho"])
        v["cost"]=.5*v["coef"]**2*v["a"]
        v["binding"]=hashlib.sha256((v["model_id"]+method).encode()+v["prior"].tobytes()).hexdigest()
    return v

def bind(m,scores):
    tab=mc.table(m,scores)
    tab.update(method=m["method"],binding=m["binding"])
    return tab

def classes(m,delta,both=False):
    # For simultaneous MC draws, reuse the first two likelihood terms exactly.
    y=delta@m["W"].T
    b=y@m["U"].T
    h=m["coef"]
    z=m["cost"]
    mix=b*h[0]-z[0]
    result={}
    for j in range(1,4 if both or m["method"]=="Class4" else 2):
        np.logaddexp(mix,b*h[j]-z[j],out=mix)
        if j not in (1,3):continue
        method="Class"+str(j+1)
        if not both and method!=m["method"]:continue
        values=mix-math.log(j+1)+m["prior"]
        tol=1e-10+1e-12*np.abs(values.max(axis=1))
        idx,first,count,_=mc.shortlist(-values,tol)
        top=np.take_along_axis(values,idx,axis=1)
        score=np.logaddexp.reduce(top,axis=1)
        mc.require(np.isfinite(score).all(),"NUMERIC")
        result[method]=dict(score=score,first_n=first.astype(np.int32),n=count,idx=idx,
                          improved=np.ones(len(score),bool),dot=b)
    return result

def draw_classes(m,stream):
    n={1:mc.B,2:mc.CHECK,3:128}[stream]
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(mc.seed(m,stream))))
    out={k:{j:[] for j in ("score","improved","first_n","n")} for k in METHODS[1:]}
    for start in range(0,n,mc.BATCH):
        e=rng.standard_normal((min(mc.BATCH,n-start),m["q"]))@m["L"].T
        for k,r in classes(m,e,True).items():
            for j in out[k]:out[k][j].append(r[j])
    return {k:{j:np.concatenate(a) for j,a in v.items()} for k,v in out.items()}

def reduce_case(m,obs):
    """Only joint sees the pair of centered frames, with no identifier or scenario."""
    kind=m["method"]
    if kind!="joint":return obs
    mc.require(type(obs)==dict and set(obs)==(mc.OBS-{"delta"})|{"current","baseline"},"FIELDS")
    y0,y1=obs["baseline"],obs["current"]
    for x in (y0,y1):
        mc.require(isinstance(x,np.ndarray) and x.shape==(m["q"],) and x.dtype==np.float64 and
                   np.isfinite(x).all(),"FRAME")
    y=(y1.reshape(-1,2)-y0.reshape(-1,2).mean(axis=0)).ravel()
    return dict({k:t for k,t in obs.items() if k not in ("baseline","current")},delta=y)

def infer(m,cuts,obs):
    try:
        method=m["method"]
        mc.require((method,m["binding"])==(cuts["method"],cuts["binding"]),"METHOD_MISMATCH")
        obs=reduce_case(m,obs)
        if method not in METHODS[1:]:
            v=mc.infer(m,cuts,obs,"mc")
            if v["interval"]:v["interval"]=[min(.8,max(0.,z)) for z in v["interval"]]
            return v
        mc.check_model(m,cuts)
        mc.require(type(obs)==dict and obs.keys()==mc.OBS,"FIELDS")
        for k in ("support","reference","loads","channels","model_id"):
            mc.require(obs[k]==m[k],k.upper())
        x,w=obs["delta"],obs["valid"]
        mc.require(isinstance(x,np.ndarray) and x.shape==(m["q"],) and x.dtype==np.float64
                   and np.isfinite(x).all(),"DELTA")
        mc.require(isinstance(w,np.ndarray) and w.shape==x.shape and w.dtype==bool and w.all(),"MISSING")
        f=classes(m,x[None])[method]
        alarm,refusal,numer=mc.decide(f,cuts,"mc")
        group=int(f["first_n"][0])
        ix=f["idx"][0,:f["n"][0]]
        pre=[m["ids"][i] for i in ix]
        issue=alarm[0] and group==1
        ci=est=None
        if issue:
            k=int(method[-1])
            i=ix[0]
            ll=m["coef"][:k,i]*f["dot"][0,i]-m["cost"][:k,i]
            w=np.exp(ll-ll.max())
            w/=w.sum()
            est=float(w@LEVELS[:k])
            ci=LEVELS[np.searchsorted(w.cumsum(),[.025,.975])].tolist()
        return dict(applicable=True,score=float(f["score"][0]),alarm=bool(alarm[0]),
                    refusal=bool(refusal[0]),pre=pre,candidates=pre if alarm[0] and not refusal[0] else [],
                    first=pre[0] if issue else None,estimate=est,interval=ci,p_mc=float(numer[0]/10000),
                    group_n=group,improved=True,over_budget=group>3,failure="TIE_OVERFLOW" if refusal[0] else "")
    except mc.Invalid as e:return mc.reject(str(e))
    except (TypeError,ValueError,ArithmeticError,KeyError,IndexError):return mc.reject("INVALID_INPUT")
