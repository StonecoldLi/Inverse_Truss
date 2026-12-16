"""Small E fixtures use only invented tensors; no production datasets, fitting or GPU."""
from . import dataset,metrics
import numpy as np


def model_checks(seed):
    import torch
    from .model import Net,prepare,predict_pairs
    n=5
    edges=np.array([[0,1],[1,2],[2,3],[3,0],[0,4],[1,4],[2,4],[3,4]])
    x=dict(xyz_m=np.array([[0.,0,0],[2.,0,0],[2.,1,0],[0.,1,0],[1.,.5,-.6]]),
           connectivity=edges,supports=np.array([[1,1,1],[0,1,1],[0,0,1],[0,0,1],[0,0,0]],bool),
           actual_force_N=np.arange(15).reshape(5,3)*30.,member_role=np.arange(8)%3,
           continuous_damage=np.zeros(8),**{k:np.repeat(v,8) for k,v in dict(E_Pa=206e9,nu=.3,
                             density_kg_m3=7850.,outer_diameter_m=.159,wall_m=.006,area_m2=.002).items()})
    torch.random.default_generator.manual_seed(seed)
    net=Net().double().eval()
    def graph(a):
        return prepare(a,"cpu",torch.float64)
    a=graph(x)
    b=graph(x|dict(case_id="forbidden",role="V",ordinal=17,truth=np.ones(80),parent="sentinel"))
    c=graph(x|dict(connectivity=edges[:,::-1].copy()))
    (pa,pb),(pc,pd)=predict_pairs(net,[(a,b),(c,a)])
    yes=lambda ok:"accept" if ok else "incorrect"
    comp=lambda i,j:all(torch.equal(i[k],j[k]) for k in ("u","N"))
    checks=[]
    def check(name,cond,**extra):
        checks.append(dict(case_id="E-NET-"+name,fixture=name,expected="accept",actual=yes(cond),**extra))
    check("metadata",comp(pa,pb) and all(torch.equal(a[k],b[k]) for k in a if torch.is_tensor(a[k])))
    check("reverse",comp(pa,pc))
    # Hold the physical batch slot fixed for the bitwise isolation control.
    # A cross-slot comparison also moves vectorized CPU kernel boundaries.
    other=graph(x|dict(actual_force_N=-x["actual_force_N"]))
    (_, _),(_,tail)=predict_pairs(net,[(other,other),(other,a)])
    check("shared",comp(tail,pd))
    diff={q:float((pa[q]-pd[q]).detach().norm()) for q in ("u","N")}
    ratio=max(diff[q]/max(float(pa[q].detach().norm()),float(pa["s"+q])) for q in ("u","N"))
    check("slot-permutation",ratio<=1e-10,l2=diff,ratio=ratio)
    check("supports",len(pa["u"])==int((~x["supports"]).sum()) and len(pa["N"])==8)
    p=np.sqrt((x["actual_force_N"]**2).sum()+1)
    check("scales",abs(float(pa["su"])-p*2/(206e9*.002))<1e-16 and abs(float(pa["sN"])-p)<1e-12)
    check("four",len(net.layers)==4 and not any(isinstance(m,(torch.nn.BatchNorm1d,torch.nn.Dropout)) for m in net.modules()))
    def fn(t):
        graph0=prepare(x,"cpu",torch.float64,d=torch.arange(1,9,dtype=torch.double)*t/8)
        y=net(graph0)
        return torch.cat([y["u"]/y["su"],y["N"]/y["sN"]])
    zero=torch.tensor(0.,dtype=torch.double,requires_grad=True)
    base,ad=torch.autograd.functional.jvp(fn,zero,torch.ones_like(zero),strict=True)
    h=.0005
    fd=(-3*base+4*fn(zero+h)-fn(zero+2*h))/(2*h)
    err=float(((fd-ad).norm()/ad.norm()).detach())
    check("smooth-zero",ad.norm()>0 and err<=1e-5,error=err)
    def initialization(meta):
        import hashlib
        torch.random.default_generator.manual_seed(seed)
        ordered=np.random.Generator(np.random.PCG64(seed)).permutation(36)
        healthy=graph(x|meta)
        state=Net().double().eval()
        val=state(healthy)
        # The forbidden labels never participate in the six-parent validation observations.
        v={i:float(val["N"].detach().norm())/i for i in (1,2)}
        return (hashlib.sha256(b"".join(y.detach().numpy().tobytes() for y in state.parameters())).hexdigest(),
                ordered.tolist(),metrics.choose(v,2),v)
    check("unused-labels",initialization({"B":1.})==initialization({"B":-100.,"R":np.nan,"ood":.3}))
    return checks


def cases(seed):
    from . import regressions
    result=[]
    for group,fn in (("metric",metrics.fixtures),("data",dataset.fixtures),("network",lambda:model_checks(seed)),
                     ("regression",regressions.fixtures)):
        for r in fn():
            entry=dict(case_id=r["case_id"],layer=group,cohort="E",fixture=r["fixture"],expected=str(r["expected"]))
            result.append((entry,r|dict(actual=str(r["actual"]))))
    if len({r["case_id"] for r,_ in result})!=len(result) or not result:
        raise ValueError("fixture_ids")
    return result
