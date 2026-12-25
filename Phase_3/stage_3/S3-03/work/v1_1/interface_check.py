"""Deterministic synthetic tests in a separate process. No archive files or review outputs."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,importlib.util,json,time,datetime
from pathlib import Path
import psutil,threadpoolctl
from scipy.special import logsumexp
from moments import (np,math,require,conditional,score_with_moments,posterior,soft,
                     fixed_projection,candidate_gain,distinct_gain_for_diagnostic)

HERE=Path(__file__).resolve().parent
UP=HERE.parents[2]/'S3-02/work'
PINS={'v1_1/scorer.py':'49bf34bf8b17dea068966fbde902665662910eadd8affb8e6b4fa08082dfcaea',
      'v1_1/integrals.py':'8e625b2b75696047c149d638d1eae9e1aa90f9eb8a75d7459177906c6c062298',
      'v1_1/evaluation/check_input.py':'480f9cea1b511ad3e9882adbab637c19ad674d434c3a28aedbfbd992fc3d9b1a',
      'v1_2/gate.py':'43b9db8b84f735158608c18f5176ed050fb6df9ec26d9aeeba8da0c628470324'}

def gate():
    for n,pin in PINS.items():
        require(hashlib.sha256((UP/n).read_bytes()).hexdigest()==pin,n)
    spec=importlib.util.spec_from_file_location('_checked_gate',UP/'v1_2/gate.py')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def grids(scorer):
    cases=[('peak',8.,64*.2/(1-r*.2),r) for r in (0.,.5,.8,.9,.95)]
    cases.extend([('weak',1.,0.,.9),('blind',0.,0.,.5),('left',50.,-50.,.7),
                  ('right',50.,1100.,.7),('narrow',512.,512.**2*.2,.5)])
    rows=[]
    for method in ('B','C'):
        for name,s,b,r in cases:
            res=conditional(method,s,b,r)
            logz,d1,d2=scorer.evidence(method,[s],[b],[r],return_moments=True)
            require((d1 is None)==(d2 is None)==(method=='B'),'upstream fields')
            if method=='C':
                require(max(abs(d1[0]-res['d_mean']),abs(d2[0]-res['d_second']))<=2.e-11,'C d mismatch')
            require(abs(res['logz']-logz[0])<=2e-9,'log evidence mismatch')
            if name=='blind':
                if method=='B':
                    a,b1=.1/.95,.25/.875
                    require(abs(res['c_mean']-(a+b1)/2)<1e-14 and
                            abs(res['c_second']-(a*a+a*b1+b1*b1)/3)<1e-14,'blind B analytic')
                else:
                    require(abs(res['d_mean']-.175)<1e-14 and abs(res['d_second']-.0325)<1e-14,'blind C analytic')
            rows.append(dict(case=name,method=method,rho=r,s=s,b=b,**res,
              vendor_logz=float(logz[0]),vendor_d_mean=None if d1 is None else float(d1[0]),
              vendor_d_second=None if d2 is None else float(d2[0])))
    return rows

def suite(g):
    scorer=g.scorer
    rows=[];checks=[]
    def test(label,ok):
        require(ok,label)
        checks.append(dict(check=label,result='pass'))
    def rejects(label,f):
        try:f()
        except ValueError as e:
            checks.append(dict(check=label,result='expected rejection',reason=str(e)))
        else: raise AssertionError(label)
    def packet(pred):
        x={k:pred[k] for k in ('leader','pre','point','score','log_norm')}
        x['groups']=pred['groups'][:4]
        return g.inspect(x,pred['logw'],len(pred['logw']))
    def one(T,y,m='B'):
        model=scorer.Model(T,[.5]*6,[0,0,1,1,2,2])
        raw=model.score(y,m)
        out=score_with_moments(model,y,m)
        require(all(np.array_equal(out[k],raw[k]) for k in ('point','score','leader','pre','logw','log_norm'))
                 and out['groups']==raw['groups'],'invariant B/C fields')
        return out
    def synthetic(logw):
        # A stipulated conditional c distribution, not fitted to any observations.
        score,pre,leader,groups=scorer.rank(logw)
        n=len(logw)
        c=np.full(n,.175/(1-.5*.175))
        return dict(logw=logw,score=score,pre=pre,leader=leader,groups=groups,
                    point=.15 if leader else None,log_norm=float(logsumexp(logw)),
                    c_mean=c,c_second=c*c+.002)
    def observe(name,pred,p,M,ta=-1.24,tu=.55,status='ok'):
        n=len(M)
        rho=np.full(n,.5)
        state=g.assess(packet(pred),ta,tu,status=status)
        snapshot=json.dumps(state,sort_keys=True)
        out=soft(pred,p,rho,M,n)
        pi=out['pi']
        mu=out['mu']
        cov=out['cov']
        # Independent uncentered identity. Check the whole small matrix, not only trace.
        other=M.T@((pi*pred['c_second'])[:,None]*M)-np.outer(mu,mu)
        require(np.max(abs(other-cov))<1e-13 and np.max(abs(cov-cov.T))<1e-13
                and np.linalg.eigvalsh(cov)[0]>=-1.e-13,'covariance')
        c,benefit=fixed_projection(state,M,mu,rho)
        gain=[candidate_gain(M[i],mu,rho[i])[1] for i in range(n)]
        diag=distinct_gain_for_diagnostic(gain)
        require(snapshot==json.dumps(state,sort_keys=True),'hard decision changed')
        require(not c or state['write']==state['first']==state['issued'][0],'candidate')
        x=np.sort(pi)[::-1]
        conditional_pi=np.sort(out['given'])[::-1]
        n_eff=1/float(out['given']@out['given'])
        trace=float(np.trace(cov))
        row=dict(case=name,p=p,alarm_tau=ta,update_tau=tu,score=pred['score'],alarm=state['alarm'],
             issued='|'.join(map(str,state['issued'])),first=state['first'],hard_write=state['write'],
             d_hat=state['d_hat'],health=out['healthy'],top_given_damage=conditional_pi[0],
             top_mass=x[0],gap=x[0]-x[1],relative_ratio=conditional_pi[0]/conditional_pi[1] if conditional_pi[1]>0 else None,
             effective_count_inverse_simpson=n_eff,median_mass_gt_half=bool(x[0]>.5),mean_norm=np.linalg.norm(mu),
             mean_1=mu[0],mean_2=mu[1],var_1=cov[0,0],cov_12=cov[0,1],trace_cov=trace,
             sqrt_trace=math.sqrt(trace),rms_component_sd=math.sqrt(trace/len(mu)),
             fixed_prediction_c=c,fixed_gain=benefit,diag_gain_1=gain[0],diag_gain_2=gain[1],
             diag_unique_gain_rod=diag)
        rows.append(row)
        return row
    E=np.eye(6)
    T=10*E
    y=np.array([2.6,.2,.1,-.1,0.,-.2])
    base=one(T,y)
    sweep=[observe('p_sweep',base,p,E) for p in (.1,.01,1.e-4,1.e-6,1.e-9,0.)]
    test('hard_state_independent_of_p',all(r['hard_write']==1 and r['issued']=='1|2|3' for r in sweep))
    test('zero_limit',sweep[-1]['mean_norm']==sweep[-1]['trace_cov']==sweep[-1]['fixed_prediction_c']==0.)
    test('small_p',abs(sweep[-2]['mean_norm']/sweep[-3]['mean_norm']*1000-1.)<1e-5 and
         abs(sweep[-2]['sqrt_trace']/sweep[-3]['sqrt_trace']*math.sqrt(1000)-1.)<1e-5)
    test('fixed_gain_boundary',sweep[0]['fixed_gain']>0 and all(r['fixed_gain']==0 for r in sweep[1:]))
    test('posterior_zero_median',all(not r['median_mass_gt_half'] for r in sweep))
    rc=observe('C_smoke',one(T,y,'C'),.5,E)
    test('C_smoke',rc['fixed_gain']>0 and rc['top_mass']>.5)
    tied=T.copy();tied[1]=tied[0]
    t=observe('leader_tie',one(tied,np.array([2.2,0,0,0,0,0])),.5,E)
    test('tie_preserve_review',t['alarm'] and t['issued']=='1|2' and t['hard_write'] is None and
         t['first'] is None and t['fixed_prediction_c']==0.)
    test('tie_diagnostic',t['diag_gain_1']==t['diag_gain_2']>0 and t['diag_unique_gain_rod'] is None)
    test('full_covariance',abs(t['mean_1']-t['mean_2'])<1.e-15 and t['cov_12']<0 and
         abs(t['cov_12']+t['mean_1']*t['mean_2'])<1e-15)
    test('near_tie_diagnostic',distinct_gain_for_diagnostic([1.,1.+1e-13]) is None)
    test('equal_to_no_change',candidate_gain([1.],[.05],0.)==(0.,0.))
    same=E.copy(); same[1]=same[0]
    u=observe('different_rods_same_service',base,.5,same)
    test('unique_located_rod_no_rescan',u['hard_write']==1 and u['fixed_gain']>0 and u['diag_unique_gain_rod'] is None)
    inactive=E.copy(); inactive[0]=0.
    u=observe('service_zero',base,.5,inactive)
    test('zero_service',u['hard_write']==1 and u['fixed_prediction_c']==0 and u['mean_1']==u['var_1']==0.)
    invisible=T.copy();invisible[0]=0
    blank=one(invisible,-np.ones(6))
    off=observe('obs_blind_service_blind',blank,.5,inactive,-10.,-10.)
    on=observe('obs_blind_service_active',blank,.5,E,-10.,-10.)
    test('zero_template_no_write',all(r['alarm'] and r['issued']=='1' and r['first']==1 and
           r['hard_write'] is None and r['fixed_prediction_c']==0 for r in (off,on)))
    test('service_sensitive_even_when_blind',off['mean_1']==off['var_1']==0 and
         abs(on['mean_1']-on['top_mass']*(.1/.95+.25/.875)/2)<1e-14 and on['var_1']>0)
    for name,gap in [('nearly_flat',1.e-8),('ratio_2p5',math.log(2.5))]:
        pred=synthetic(np.r_[gap,np.zeros(99)])
        for p in (1.-1.e-12,.01):
            u=observe(name,pred,p,np.eye(100))
            test(name+'_p'+str(p),u['hard_write']==1 and u['top_mass']<.025 and u['fixed_gain']==0)
            if name=='ratio_2p5':
                require(abs(u['relative_ratio']-2.5)<1e-13 and
                    abs(u['top_mass']-2.5/(101.5+(1-p)/p))<1.e-14,'ratio vs posterior')
    # Same normalized gap (.10) at p=1, different mass and median decision.
    x=observe('equal_gap_two',synthetic(np.r_[np.log([55.,45.]),np.full(98,-np.inf)]),1.,np.eye(100))
    y2=observe('equal_gap_many',synthetic(np.log(np.r_[10.9,np.full(99,.9)])),1.,np.eye(100))
    test('normalized_gap_is_not_total_mass',abs(x['gap']-y2['gap'])<1e-14 and
         x['median_mass_gt_half'] and not y2['median_mass_gt_half'] and
         x['hard_write']==y2['hard_write']==1)
    for label,ta,tu,status in [('no_alarm',2.,2.,'ok'),('gray',0.,2.,'ok'),
                                  ('loc_R',0.,.55,'loc_R'),('mech_R',0.,.55,'mech_R')]:
        u=observe(label,base,.99,E,ta,tu,status)
        test('no_resurrection_'+label,u['alarm']==(label!='no_alarm') and u['hard_write'] is None and
             u['fixed_gain']==0 and u['diag_gain_1']>0 and bool(u['issued'])==(label in ('gray','mech_R')))
    test('partial_zero',np.array_equal(posterior([0.,-np.inf,-np.inf],.5,3)[1],[.5,0,0]))
    test('large_log_odds',posterior([1000.,-np.inf,0.],1e-9,3)[1][0]==1.)
    for method in ('B','C'):
        for sign in (-1,1):
            r=one(T,np.array([sign*12.,-30.,-30.,-30.,-30.,-30.]),method)
            endpoint=.1 if sign<0 else .25
            test('clip_'+method+str(sign),.1<=r['point']<=.25 and
                 abs(r['point']-endpoint)<=math.ulp(endpoint))
            checks[-1].update(observed=r['point'],target=endpoint)
    rejects('partial_roster',lambda:posterior([2,1,0],.01,6))
    rejects('all_zero',lambda:posterior([-np.inf]*6,.01,6))
    rejects('invalid_p',lambda:posterior([0.]*6,-.01,6))
    rejects('missing_c_fields',lambda:soft({'logw':base['logw'],'d_mean':base['d_mean']},.5,[.5]*6,E,6))
    rejects('infeasible_second',lambda:soft(dict(base,c_second=np.zeros(6)),.5,[.5]*6,E,6))
    rejects('zero_template_nonzero_projection',lambda:conditional('B',0,1,.5))
    rejects('out_of_range',lambda:conditional('C',1,1,1.5))
    valid=g.assess(packet(base),-1.24,.55)
    rejects('second_rod',lambda:fixed_projection(dict(valid,write=2),E,np.ones(6),[.5]*6))
    return dict(moment_rows=grids(scorer),cases=rows,checks=checks)

def snapshot():
    pool=threadpoolctl.threadpool_info()
    require(pool and all(p['num_threads']==1 for p in pool),'threads')
    return pool

if __name__=='__main__':
    start=time.perf_counter()
    g=gate()
    np.linalg.eigvalsh(np.eye(3));snapshot()
    before=snapshot()
    res=suite(g)
    after=snapshot()
    require(after==before,'thread change')
    mem=psutil.Process().memory_info()
    count=sum(len(r) for r in res.values())
    rec=dict(pools_before=before,pools_after=after,pools_unchanged=before==after,inputs=PINS,
             fixtures_and_checks=count,elapsed=time.perf_counter()-start,peak_bytes=getattr(mem,'peak_wset',mem.rss),
             at=datetime.datetime.now().astimezone().isoformat())
    require(rec['elapsed']<900 and rec['peak_bytes']<4*2**30 and count<=200,'budget')
    print(json.dumps(dict(result=res,receipt=rec),allow_nan=False,sort_keys=True))
