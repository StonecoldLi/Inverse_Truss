"""S3-03 deterministic, artificial interface probes. No archived cases or random draws."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'

import numpy as np
import threadpoolctl

D=Path(__file__).resolve().parent
W=D.parents[1]/'S3-02'/'work'
V=W/'v1_1'
U=W/'v1_2'
PINS={W:'01a4798e2f1bb7a8b9a0eb690c22371787c051220133414716eb4522e2a64835',
      V:'c4f5783158719cc237acebef2ab6f3b06d2f65c9fcb6a5c346fcf2bdd1be3568',
      U:'56b1a7d3e9af581835ad67b635a2005f1cdb5be070d4956589f21ff6c59540db'}


def require(ok,name):
    if not ok:
        raise ValueError(name)


def inputs():
    h={}
    for base,pin in PINS.items():
        m=base/'delivery.sha256'
        raw=m.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==pin,m)
        h[m.relative_to(W).as_posix()]=pin
        files=dict(row.split('  ',1)[::-1] for row in raw.decode().splitlines())
        for path in (V/'scorer.py',V/'integrals.py',V/'evaluation/check_input.py',U/'gate.py'):
            if base!=(U if path.parent==U else V):
                continue
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            require(sha==files[path.relative_to(base).as_posix()],path)
            h[path.relative_to(W).as_posix()]=sha
    spec=importlib.util.spec_from_file_location('_gate12',U/'gate.py')
    g=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=g
    spec.loader.exec_module(g)
    return g,h


def packet(g,r):
    compact={k:r[k] for k in ('leader','pre','point','score','log_norm')}
    compact['groups']=r['groups'][:4]
    return g.inspect(compact,r['logw'],len(r['logw']))


def run():
    g,inputs_used=inputs()
    s=g.scorer
    cases=[]
    def check(key,actual,expected):
        require(actual==expected,key)
        cases.append(dict(key=key,actual=actual,expected=expected))
    def refuse(key,fn,*args):
        try:
            fn(*args)
        except ValueError:
            check(key,'rejected','rejected')
        else:
            raise ValueError('accepted '+key)
    def state(key,r,a,issued,first,write,hold=None,point=0.):
        fields=('alarm','issued','first','write','hold','d_hat')
        actual={k:r[k] for k in fields}
        actual['d_hat']=round(actual['d_hat'],12)
        expected=dict(zip(fields,(a,issued,first,write,hold,round(point,12))))
        require(abs(r['d_hat']-point)<=2e-14,key+' point')
        check(key,actual,expected)

    # Ordinal inputs only. 2000 is chosen to give integer ranks for all seven tails.
    ranks=[]
    for q,k in zip((.04,.02,.01,.005,.002,.001,.0005),(1920,1960,1980,1990,1996,1998,1999)):
        cut=s.calibrate(range(49,-1951,-1),q)
        check('rank_'+str(q),cut,dict(rank=k,n=2000,tau=float(k-1951),equal=1,above=2000-k))
        ranks.append(cut['tau'])

    # Independent physical check: six equally likely rods. A direct erf integral
    # of exp(10yc - 50c^2) on the uniform c interval, without the production kernel.
    y=np.array([2.,1.,.8,.3,-.5,-1.]).reshape(3,2)
    T=(10.*np.eye(6)).reshape(6,3,2)
    sd=.00125
    sigma=math.sqrt(2.)*sd
    rho=[.5]*6
    role=[0,0,1,1,2,2]
    raw=s.Model(T*sigma,rho,role,sd).score(y*sigma,'B')
    white=s.Model(T,rho,role).score(y,'B')
    lo,hi=.10/.95,.25/.875
    def integral(t):
        phi=lambda c: math.erf((10*c-t)/math.sqrt(2))
        return math.exp(t*t/2)*math.sqrt(math.pi/2)*(phi(hi)-phi(lo))/(10*(hi-lo))
    w=[integral(float(t))/6 for t in y.flat]
    ref=math.log(math.fsum(w[:3]))
    for name,r in [('two_frames',raw),('whitened',white)]:
        require(max(abs(r['logw']-np.log(w)))<1.e-11,name+' full vector')
        require(abs(r['score']-ref)<1.e-12 and abs(r['point']-2./11)<2.e-14,name+' score')
        check(name,[round(r['score'],11),r['pre'],r['leader']], [round(ref,11),[1,2,3],1])

    p=packet(g,raw)
    state('same_cut',g.assess(p,ranks[0]),True,[1,2,3],1,1,point=2./11)
    state('higher_update_cut',g.assess(p,ranks[0],ranks[3]),True,[1,2,3],1,None)
    state('no_write',g.assess(p,ranks[0],allow_write=False),True,[1,2,3],1,None)
    state('loc_R',g.assess(p,ranks[0],status='loc_R'),True,[],None,None)
    state('mech_R',g.assess(p,ranks[0],status='mech_R'),True,[1,2,3],1,None)
    state('lost_rank',g.assess(None,1.,status='failed',stage='post',confirmed=True),True,[],None,None)
    state('over_during',g.assess(p,1.,status='over_budget',stage='during',confirmed=False),None,[],None,None)
    state('over_post',g.assess(p,1.,status='over_budget',stage='post',confirmed=False),False,[],None,None)

    # The top member is unique but has zero sensitivity. It may be reviewed only.
    blank=T.copy()
    blank[0]=0.
    invisible=packet(g,s.Model(blank,rho,role).score(-np.ones((3,2)),'B'))
    state('zero_template',g.assess(invisible,-10.),True,[1],1,None)
    def fixed(x,submitted=None):
        score,pre,leader,groups=s.rank(x)
        r=dict(score=score if submitted is None else submitted,pre=pre,leader=leader,
               point=.15 if leader else None,groups=groups[:4],
               log_norm=math.log(math.fsum(math.exp(t) for t in x)))
        return g.inspect(r,x,len(x))
    state('tie_first',g.assess(fixed([2.,2.,1.,0.]),0.),True,[1,2,3],None,None)
    state('tie_cross',g.assess(fixed([3.,2.,1.,1.]),0.),True,[1,2],1,1,point=.15)
    state('tie_all',g.assess(fixed([0.]*4),0.),True,[],None,None)
    weights=[1.,-math.inf,-math.inf,-math.inf]
    valid=fixed(weights)
    state('alarm_equal',g.assess(valid,1.),False,[],None,None)
    state('write_equal',g.assess(valid,0.,1.),True,[1],1,None)
    state('write_above',g.assess(valid,0.,math.nextafter(1.,0.)),True,[1],1,1,point=.15)
    spoof=fixed(weights,1.+1.e-10)
    state('disputed_alarm',g.assess(spoof,1.),None,[],None,None,'alarm')
    state('preserve_alarm',g.assess(spoof,1.,confirmed=True),True,[],None,None,'alarm')
    state('disputed_write',g.assess(spoof,0.,1.),True,[1],1,None,'update')
    refuse('inverted_thresholds',g.assess,p,1.,0.)
    refuse('no_finite_mass',s.rank,[-math.inf]*4)
    allowed=g.assess(p,ranks[0])
    refuse('second_member_write',g.check_published,allowed,dict(allowed,write=2))
    # A dispersed vector still has a unique leader. This is not a calibrated posterior.
    diffuse=fixed([1.e-8]+[0.]*99)
    state('diffuse_no_extra_rule',g.assess(diffuse,0.),True,[1],1,1,point=.15)
    return dict(scope='synthetic interface only',base='S3-02/work',sha256=inputs_used,
                count=len(cases),cases=cases)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    args=parser.parse_args()
    result=run()
    pools=threadpoolctl.threadpool_info()
    require(pools and all(x['num_threads']==1 for x in pools),'thread count')
    data=(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    path=D/'interface_checks.json'
    if args.build:
        with path.open('xb') as f:
            f.write(data)
    require(path.read_bytes()==data,'interface checks drift')
    print('PASS',result['count'],'deterministic interface checks; no observations')
