"""Execution-side deterministic smoke and boundary checks, not independent review."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import math, hashlib, json, sys
import numpy as np
from scorer import Model, rank, calibrate, release

ROOT = Path(__file__).resolve().parent

def close(a,b):
    if type(b) is float:
        return isinstance(a,(float,np.floating)) and math.isclose(float(a),b,rel_tol=0.,abs_tol=2e-13)
    if isinstance(b,dict):
        return all(k in a and close(a[k],v) for k,v in b.items())
    if isinstance(b,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return type(a)==type(b) and a==b

def run():
    outcomes = []
    def verify(group,key,actual,expected):
        if isinstance(expected,dict):
            actual = {k:actual[k] for k in expected}
        if not close(actual,expected):
            raise ValueError((group,key,actual,expected))
        outcomes.append(dict(group=group,key=key,expected=expected,observed=actual))
    def refused(key,fn,*args,**kwargs):
        try:
            fn(*args,**kwargs)
        except ValueError as e:
            outcomes.append(dict(group='reject',key=key,expected='ValueError',observed=str(e)))
        else:
            raise ValueError('not rejected '+key)

    def test_rank(key,x,pre,first,groups,score):
        y,p,f,g = rank(x)
        verify('rank',key,dict(pre=p,first=f,groups=g,score=y),
               dict(pre=pre,first=first,groups=groups,score=score))
    test_rank('three_tied',[0.]*3,[1,2,3],None,[[1,2,3]],math.log(3.))
    test_rank('four_tied',[0.]*4,[],None,[[1,2,3,4]],math.log(3.))
    test_rank('two_first',np.log([5.,5.,4.,1.]),[1,2,3],None,[[1,2],[3],[4]],math.log(14.))
    test_rank('three_four',np.log([7.,6.,3.,3.,1.]),[1,2],1,[[1],[2],[3,4],[5]],math.log(16.))
    test_rank('cross_chain',[0.,-.8e-12,-1.6e-12,-2.4e-12],[],None,
              [[1,2,3,4]],math.log(3.)-.8e-12)
    test_rank('edge_equal',[0.,-1e-12],[1,2],None,[[1,2]],math.log(2.)-.5e-12)
    test_rank('edge_outside',[0.,math.nextafter(-1e-12,-math.inf)],[1,2],1,[[1],[2]],math.log(2.)-.5e-12)
    test_rank('underflow',[-801.,-802.,-803.,-804.],[1,2,3],1,[[1],[2],[3],[4]],
              -801.+math.log(1.+math.exp(-1)+math.exp(-2)))
    test_rank('three_exact_zeros',[1.,-math.inf,-math.inf,-math.inf],[1],1,[[1],[2,3,4]],1.)
    for key,values in [('all_zero',[-math.inf]*5),('rank_nan',[math.nan,0.]),
                       ('rank_positive_infinity',[math.inf,1.]),('rank_empty',[])]:
        refused(key,rank,values)
    cal = list(range(22))+[22.,22.,24.]
    verify('calibrate','rank_and_equal',calibrate(cal[::-1]),dict(rank=24,n=25,tau=22.,equal=2,above=1))
    verify('calibrate','ceil',calibrate(list(range(30))),dict(rank=29,n=30,tau=28.,equal=1,above=1))
    refused('calibration_missing',calibrate,[0.,math.nan])
    refused('calibration_empty',calibrate,[])
    refused('calibration_alpha',calibrate,cal,1.)

    # Three equal role sizes. All templates invisible, so every likelihood is one.
    tied = Model(np.zeros((6,1)),np.zeros(6),[0,0,1,1,2,2])
    # Four identical minor rods, one singleton role. t=8*I, b_5=8*y_5.
    roles = [0,0,1,1,2]
    model = Model(8.*np.eye(5),np.full(5,.5),roles)
    blank = Model(np.diag([8.,8.,8.,8.,0.]),np.full(5,.5),roles)
    y = [-6.]*4+[6.]
    empty = dict(issued=[],first=None,write=None,d_hat=0.)
    pos = dict(pre=[5],issued=[5],first=5,write=None,d_hat=0.)
    for method in 'ABC':
        all_tied = tied.score([0.],method)
        verify('tie',method+'_pre',all_tied,
               dict(pre=[],leader=None,point=None,score=math.log(.5),log_norm=0.))
        verify('tie',method+'_preserve',release(all_tied,-1.),dict(empty,alarm=True))
        unobserved = blank.score(y,method)
        verify('zero',method+'_singleton',unobserved,dict(pre=[5],leader=5,point=None))
        verify('zero',method+'_no_write',release(unobserved,-2.),dict(pos,alarm=True))
        # d_hat=clip(c/(1+.5*c)), c=y_5/8. For 1.5, d=6/35.
        for key,value,amp in [('low',0.,.1),('interior',1.5,6./35.),('high',6.,.25)]:
            pred = model.score([-6.]*4+[value],method)
            verify('point',method+'_'+key,release(pred,-5.),
                   dict(pre=[5],issued=[5],alarm=True,first=5,write=5,d_hat=amp))

    p = model.score(y,'C')
    tau = p['score']
    verify('release','threshold_equals_score',release(p,tau),dict(empty,alarm=False,pre=[5]))
    verify('release','update_equals_score',release(p,0.,tau),dict(pos,alarm=True))
    verify('release','one_ulp_above',release(p,math.nextafter(tau,-math.inf)),
           dict(pos,alarm=True,write=5,d_hat=.25))
    verify('release','loc_R',release(p,0.,status='loc_R'),dict(empty,alarm=True,pre=[5]))
    for status in ('mech_R','no_update'):
        verify('release',status,release(p,0.,status=status),dict(pos,alarm=True))
    verify('release','forbid_update',release(p,0.,allow_write=False),dict(pos,alarm=True))
    for stage,confirmed,alarm in [('pre',False,None),('during',False,None),('post',False,False),
                                   (None,False,None),(None,True,True),('during',True,True),
                                   ('post',True,True),('post',None,None)]:
        verify('stage','over_'+str(stage)+'_'+str(confirmed),
               release(p if confirmed else None,0.,status='over_budget',stage=stage,confirmed=confirmed),
               dict(empty,alarm=alarm,pre=[5] if confirmed else None))
    verify('stage','lost_alarm',release(p,0.,status='failed',stage='during'),
           dict(empty,alarm=None,pre=[5]))
    verify('stage','lost_rank',release(None,0.,status='failed',stage='post',confirmed=True),
           dict(empty,alarm=True,pre=None))

    refused('bad_sd',Model,np.eye(5),np.zeros(5),roles,0.)
    refused('bad_template',Model,np.full((5,2),math.nan),np.zeros(5),roles)
    refused('missing_role',Model,np.eye(5),np.zeros(5),[0,0,1,1,1])
    refused('bad_observation',model.score,[math.nan]*5)
    refused('observation_shape',model.score,y[:-1])
    refused('wrong_method',model.score,y,'D')
    refused('threshold_inverted',release,p,2.,1.)
    refused('threshold_nan',release,p,math.nan)
    refused('conflicting_receipt',release,p,0.,confirmed=False)
    refused('invalid_stage',release,p,0.,status='failed',stage='unrecorded')
    refused('illegal_first',release,dict(p,leader=4),0.)
    refused('invalid_amplitude',release,dict(p,point=.26),0.)
    refused('nonfinite_amplitude',release,dict(p,point=math.nan),0.)
    return outcomes

def main():
    rows=run()
    result = dict(scope='S3-02 execution-only synthetic tests. No historical or real inputs.',
                  sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                           for p in ('plan.md','scorer.py','integrals.py','test_interface.py')},
                  cases=len(rows), rejected=sum(r['group']=='reject' for r in rows),
                  float_abs_tol=2e-13, checks=rows)
    raw=(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    p=ROOT/'interface_checks.json'
    if sys.argv[1:]==['--build'] and not p.exists():
        with p.open('xb') as f:
            f.write(raw)
    if p.read_bytes()!=raw:
        raise ValueError('result or source version changed')
    print('PASS synthetic interface',len(rows),'including',result['rejected'],'rejections')

if __name__=='__main__':
    main()
