"""No-label phase. Concentration statistics from the full A0 likelihood."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def rule(k):
    z,w=np.polynomial.legendre.leggauss(k)
    return (z+1)/2,w/2
quad={k:rule(k) for k in (16,32,64,128)}

def integrals(a,b,h,cap):
    # Same change of variable as the frozen A0. Retain individual log evidences.
    u=np.divide(b,a,out=np.zeros_like(a),where=a>0).clip(0,cap)
    d=b-a*u
    rad=96/np.maximum(1.e-100,np.sqrt(d*d+96*a)+np.abs(d))
    bounds=(-np.minimum(u,rad),np.minimum(cap-u,rad))
    def measure(k,ix):
        z,w=quad[k]
        ans=0
        for bound in bounds:
            shift=bound[ix,None]*z
            v=np.exp(shift*(d[ix,None]-.5*a[ix,None]*shift))/(1+h[ix,None]*(u[ix,None]+shift))**2
            ans=ans+abs(bound[ix])*(v@w)
        return ans
    total=measure(16,slice(None))
    ix=np.arange(len(h))
    for k in (32,64,128):
        refined=measure(k,ix)
        change=np.abs(np.log(total[ix]/refined))
        assert np.isfinite(change).all()
        total[ix]=refined
        ix=ix[change>1.e-7]
        if not len(ix):break
    assert len(ix)==0 and (total>0).all()
    return u*(b-.5*a*u)+np.log(total/.8)

def evaluate(y,W,a,h,cap,selected):
    b=W@y
    norm2=y@y
    c=np.divide(b,a,out=np.zeros_like(b),where=a*cap**2>1.e-14).clip(0,cap)
    score=np.max(c*(2*b-a*c))
    ell=integrals(a,b,h,cap)
    total=logsumexp(ell)
    ld=total-np.log(len(h))
    li=logsumexp(ell[selected])-logsumexp(ell[~selected])
    logmass=ell-total
    entropy=-np.exp(logmass)@logmass/np.log(len(h))
    top=np.partition(ell,-4)[-4:]
    gap=np.max(top)-np.min(top)
    assert 0<norm2 and 0<=score<=norm2+1.e-9 and -1.e-9<=entropy<=1+1.e-9
    return dict(energy=norm2/len(y),r2=score/norm2,residual=(norm2-score)/len(y),
                entropy=entropy,gap14=gap,q=expit(li),score=score,ld=ld,li=li)

def decision(z,baseline,policy):
    # Retain original false alarm risk. Only issuance is restricted.
    alarm=int(baseline[policy+'alarm'])
    emit=int(baseline[policy+'emit'])
    issued=int(baseline[policy+'issued'])
    refused=int(baseline[policy+'refusal'])
    assert alarm==int(float(baseline['score'])>float(baseline[policy+'cut']) and int(baseline['tol_ok'])==1)
    assert emit==issued==alarm and refused==0
    keep=int(z['li']>0)
    assert keep==int(float(baseline['raw_logit_in'])>0)
    return {policy+k:v for k,v in dict(alarm=alarm,old_issued=issued,old_refusal=refused,
                                   issued=issued*keep,refusal=int(bool(refused or (emit and not keep))),
                                   final_top=baseline['top'] if emit and keep else '',
                                   final_first=baseline['first'] if issued and keep else '').items()}

def run(record):
    oof={key(r):r for r in source(B/'oof.csv')}
    assert len(oof)==7200 and not set(next(iter(oof.values()))) & {'member','member2','scope','d','d2','raw_top','weak'}
    metrics=[]
    errors={a:0. for a in ('score','ld','li','q')}
    for g in range(25,55):
        with np.load(A/f'registry/{g}.npz',allow_pickle=False) as m,np.load(A/f'replay/{g}.npz',allow_pickle=False) as o,np.load(T/f'cache/{g}.npz',allow_pickle=False) as cache:
            T0=m['T']
            ids=m['member_ids']
            h=m['rho']
            sigma=m['sigma']
            pick=m['pick']
            p=len(pick)
            assert T0.shape==(len(h),p,2) and (sigma>0).all()
            assert np.array_equal(cache['T'][:,:p],T0) and np.array_equal(cache['rho'],h)
            assert np.array_equal(cache['ids'],ids) and np.array_equal(cache['sigma'],sigma)
            assert np.array_equal(m['node_ids'][pick],cache['nodes'][:p])
            assert p==(len(cache['nodes'])+9)//10 and len(set(ids))==len(h)
            W=np.ascontiguousarray((T0/(np.sqrt(2)*sigma)).reshape(len(ids),-1))
            a=np.einsum('ij,ij->i',W,W)
            cap=.8/(1-.8*h)
            assert np.all(cap>0)
            rows=cache['row']
            assert len(set(rows))==len(rows)==40
            assert o['valid'][rows].all() and np.all(o['sigma_mm'][rows]==sigma)
            pos={str(k):i for i,k in enumerate(ids)}
            for name in conditions:
                delta=o['delta_mm'][rows] if name=='geo10' else cache[name]
                if name=='geo10':assert np.array_equal(cache['delta'][:,:p],delta)
                assert delta.shape==(40,p,2) and np.isfinite(delta).all()
                for j,r in enumerate(rows):
                    ref=oof[(g,int(r),name)]
                    record['current_key']=[g,int(r),name]
                    assert int(ref['group_n'])==1 and int(ref['failed'])==0 and int(ref['candidates'])==len(ids)
                    chosen=ref['top'].split('|')
                    assert len(chosen)==len(set(chosen))==3 and ref['first']==chosen[0]
                    selected=np.zeros(len(ids),bool)
                    selected[[pos[m] for m in chosen]]=True
                    y=(delta[j]/(np.sqrt(2)*sigma)).ravel()
                    z=evaluate(y,W,a,h,cap,selected)
                    assert np.isfinite(list(z.values())).all()
                    for field,b in [('ld','raw_logit_d'),('li','raw_logit_in'),('q','raw_in'),('score','score')]:
                        discrepancy=abs(z[field]-float(ref[b]))
                        errors[field]=max(errors[field],float(discrepancy))
                        assert discrepancy<1.e-7,(record['current_key'],field,discrepancy)
                    metrics.append(dict(g=g,row=int(r),condition=name,p=p,**z,
                                        **decision(z,ref,''),**decision(z,ref,'matched_')))
        if g%5==4:print('checked',g,len(metrics),flush=True)
    assert len(metrics)==len({key(r) for r in metrics})==7200
    doc=dict(n=len(metrics),sha256=table('unlabelled.csv',metrics),inputs=record['inputs'],max_abs_error=errors)
    save('submitted.json',doc)
    return dict(n=len(metrics),sha256=doc['sha256'],max_abs_error=errors)
protocol(run,'submit')
