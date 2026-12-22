"""Validate the information bound independently, then require the same membership event for both amplitudes."""
from driver import *
import numpy as np
from scipy.special import ndtr
from collections import defaultdict
def shared(signal,w,lam):
    # w is per rod, D has two columns. Compute a dual majorant at the recorded multiplier.
    # The objective for a single rod is w E[Phi(z+D)]-lam*Phi(z).
    # Bracket its maximum by the optima for each component. Evaluate the positive part
    # at the upper bracket and the subtraction at the lower bracket to bound rounding in z.
    near=signal.min(1)<1.e-10
    take=~near
    val=(np.maximum(w[near]-lam,0)+w[near]*signal[near].mean(1)/np.sqrt(2*np.pi)).sum()
    d=signal[take];q=w[take];b=np.log(lam/q)
    peaks=-d/2.-b[:,None]/d
    low=peaks.min(1);high=peaks.max(1)
    # Interpolation proof: share the exact same q under H0 for d=0.10 and d=0.25.
    for _ in range(65):
        z=(low+high)/2.
        logdr=-d*(z[:,None]+d/2.)
        sign=(np.logaddexp(logdr[:,0],logdr[:,1])-np.log(2.))>b
        low=np.where(sign,z,low);high=np.where(sign,high,z)
    upper=(q*ndtr(high[:,None]+d).mean(1)-lam*ndtr(low))
    lower=(q*ndtr(low[:,None]+d).mean(1)-lam*ndtr(high))
    return val+np.maximum(0.,upper).sum(),np.abs(upper-lower).sum(),int(near.sum())
def reassess():
    orig=obj('sensitivity/upper.json');validate(orig['code'])
    guide=[q for q in read('sensitivity/upper.csv') if float(q['alpha'])==.05]
    draws=defaultdict(set)
    for row in read(pin_a('private/cases.csv')):
        if row['pool']=='dev' and row['kind']=='single':draws[row['g']].add(row['member'])
    bank=defaultdict(list)
    for g,positions in sorted(draws.items()):
        with np.load(pin_a('registry/'+g+'.npz'),allow_pickle=False) as f:
            ids=f['member_ids'];cats=f['member_role'];rho=f['rho'];T=f['T'];sigma=f['sigma']
        _,counts=np.unique(cats,return_counts=True)
        assert len(counts)==3 and len(positions)==6
        prob=np.zeros(len(cats))
        for k in set(cats):prob[cats==k]=1./(3.*np.sum(cats==k))
        for noise,std in [('main',sigma),('fixed',np.array([.01,.01]))]:
            for group,dd in [('primary',[.10,.25]),('strong',[.50,.80])]:
                angles=np.stack([np.linalg.norm(((T/(1./d-rho)[:,None,None])/(np.sqrt(2.)*std)).reshape(len(cats),-1),axis=1) for d in dd],axis=1)
                for pop,mask in [('all_by_class',np.ones(len(cats),bool)),('six_drawn',np.isin(ids,list(positions)))]:
                    w=prob[mask] if pop=='all_by_class' else np.full(6,1/6)
                    assert len(angles[mask])==len(w) and abs(w.sum()-1.)<1.e-10
                    bank[pop,noise,group].append((angles[mask],w))
    out=[]
    for row in guide:
        grp=(row['population'],row['noise'],row['scope'])
        rates,wts=zip(*bank[grp])
        D=np.concatenate(rates);w=np.concatenate(wts);lam=float(row['lambda_star']);g=len(rates)
        assert g==30 and D.size==int(row['state_count'])
        # Reproduce relaxed result directly at q with component and zero-signal optima.
        z=np.log(w[:,None]/lam)/np.maximum(D,1.e-250)-D/2.
        aux=(w[:,None]*ndtr(z+D)-lam*ndtr(z))
        base=.15*lam+np.maximum(aux,0.).sum()/(g*2)
        delta=abs(base-float(row['upper']))
        tighter,bracket,near=shared(D,w,lam)
        upper=.15*lam+tighter/g+1.e-11
        assert delta<1.e-8 and upper<=base+1.e-8 and bracket/g<1.e-8
        weight=(w[:,None]*(D<=1)).sum()/(g*2)
        assert abs(weight-float(row['weight_D0_le_one']))<1.e-9
        out.append(dict(population=grp[0],noise=grp[1],scope=grp[2],n=D.size,graphs=g,alpha=.05,weak=weight,
              relaxed=base,reproduction_error=delta,same_healthy_event_upper=upper,improvement=base-upper,root_gap=bracket/g,near_zero=near))
    assert len(out)==8
    # Reasonable range under no shift, and agreement when both levels coincide.
    for d in (0.,.2,1.,10.):
        u=np.full(33,1./33)
        test=np.full((33,2),d);lam=.04
        vv,b,_=shared(test,u,lam);x=0 if d==0 else np.log(1/(lam*33))/d-d/2.
        target=0. if d==0 else ndtr(x+d)-lam*33*ndtr(x)
        assert abs(vv-target)<1e-11 and b<1e-11
    table('sensitivity/shared_event.csv',out)
    out0=dict(rows=len(out),matched=max(r['reproduction_error'] for r in out),analytic_controls=4,
           files=code('verify_bound.py display.py sensitivity/upper.csv sensitivity/shared_event.csv'))
    dump('sensitivity/shared_event.json',out0)
    return out0
