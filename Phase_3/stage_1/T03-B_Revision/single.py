"""Bayesian whole-library ranking and ten-member shortlist. All methods see one white difference."""
from driver import *
from core import *
from collections import defaultdict
def requests():
    d=defaultdict(lambda:defaultdict(list))
    for r in read(pin_b('requests.csv')):
        g=r['g'];i=int(r['row']);f=int(r['eval_fold'])
        assert f not in d[g][i] and int(split[g]['fold']) in (f,(f+1)%3)
        d[g][i].append(f)
    assert len(d)==55 and sum(len(v) for v in d.values())==3561 and sum(len(a) for v in d.values() for a in v.values())==4381
    return d
def pack(x,t,a,y,n=24):
    tic=clock();b=t@y
    estimates=project(a,b,x['rho'])
    lu,lm=evidence(a,b,x['rho'],n)
    return (b,estimates,lu,lm,duration(tic))
def decision(x,t,a,y,logprior,check=False):
    b,est,lu,lm,tm=pack(x,t,a,y)
    tic=clock();q=lm+logprior;cost=tm+duration(tic)
    ma,screen=actions(x,'M3',lm,est,tm)
    # Includes an entire evidence scan. k=10 equal continuous refits, no overall speed claim.
    m10=refit(x,'M10',t,y,screen,ma['ms'])
    out=[actions(x,'UAll',lu,est,tm,True)[0],actions(x,'U3',lu,est,tm)[0],ma,
         actions(x,'Role3',q,est,cost)[0],m10]
    if check:
        lu2,lm2=evidence(a,b,x['rho'],48)
        err=max(np.max(abs(lu-lu2)),np.max(abs(lm-lm2)))
        assert err<1.e-6,err
        return out,err
    return out
def table_rows(rows):
    return ['g','row','seed','eval_fold','method','score','tol_ok','group_n','top','amplitudes','first','rate','screen',
            'candidates','rank10','prob','clipped','over','ms']+sorted(set().union(*(s.keys() for s in rows))-set('g row seed eval_fold method score tol_ok group_n top amplitudes first rate screen candidates rank10 prob clipped over ms'.split()))
def main():
    req=requests();rows=[];cost=[]
    for g in split:
        tic=clock();x=graph(g);v=load_y(g,x);lp=prior(x)
        lookup={tuple(sc):signal(x,np.sqrt(2.)*sc) for sc in (x['sigma'],np.array([.01,.01]))}
        prep=duration(tic);worst=0.;tic=clock()
        for j in req[g]:
            y,sc=obs(v,j);t,a=lookup[tuple(v['sigma_mm'][j])]
            block,e=decision(x,t,a,y,lp,True)
            worst=max(worst,e)
            rows.extend(attach(block,g,j))
        cost.append(dict(g=g,read_cache_ms=prep,solve_and_check_ms=duration(tic),max_logBF_delta_24_48=worst,n=len(req[g]),m=len(lp)))
    assert len(rows)==5*3561
    table('pred/single.csv',rows,table_rows(rows));table('pred/single_cost.csv',cost)
    out=dict(rows=len(rows),source=code('run.py core.py single.py plan.md config.json'),sha=sha('pred/single.csv'),
             max_abs_delta=max(r['max_logBF_delta_24_48'] for r in cost),time=now())
    dump('pred/single.json',out)
    return out
