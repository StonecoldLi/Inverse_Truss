"""Illustrative sample size arithmetic only. Does not read or generate any external structures."""
from pathlib import Path
import sys,math,itertools
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
from scipy.stats import t,nct
def calc():
    weights=read(BAS/'deltas.csv')
    m={(r['tag'],r['arm'],int(r['seed']),r['key']):float(r['E']) for r in weights if r['key'] in ('dS','dW') and r['arm'] in ('V64','Learned')}
    tags=sorted({u[0] for u in m});assert len(tags)==30 and len(m)==240
    obs=[]
    for tag in tags:
        out=meta(tag)
        for g in ('dS','dW'):
            a=m[tag,'V64',0,g]
            b=np.mean([m[tag,'Learned',seed,g] for seed in SEEDS])
            out[g+'_V64']=a;out[g+'_Learned']=b;out[g+'_gain_pp']=100*(a-b)
        out['primary_pp']=.5*(out['dS_gain_pp']+out['dW_gain_pp'])
        obs.append(out)
    x=np.array([r['primary_pp'] for r in obs]);sd=x.std(ddof=1)
    assert np.isfinite(sd) and sd>0
    # Paired mother-level difference, separate from count planning. Existing development graphs only.
    bs=bootstrap(tags);lo,hi=np.quantile(x[bs].mean(axis=1),[.025,.975])
    paired=[dict(arm='V64-Learned',mothers=len(x),mean_pp=x.mean(),sample_sd_pp=sd,
                 positive_mothers=int((x>0).sum()),lo_pp=lo,hi_pp=hi,min_pp=x.min(),max_pp=x.max())]
    plan=[];alpha=.05
    def power(n,eff):
        crit=t.isf(alpha*.5,n-1);ncp=np.sqrt(n)*eff
        # P(noncentral t > c) under the positive direction. A lower-tail rejection cannot validate superiority.
        return float(nct.sf(crit,n-1,ncp))
    for factor,goal,d in itertools.product([1.,1.25],[.8,.9],[1.,2.,3.]):
        eff=d/(sd*factor);left=1;right=2
        while power(right,eff)<goal:
            left=right;right*=2
        while right-left>1:
            mid=(right+left)//2
            if power(mid,eff)>=goal:right=mid
            else:left=mid
        n=right
        assert power(n,eff)>=goal and (n==2 or power(n-1,eff)<goal)
        n15=max(2,math.ceil(n/15))*15
        plan.append(dict(target_gain_pp=d,observed_sd_pp=sd,dispersion_multiplier=factor,planning_sd_pp=sd*factor,
            alpha_two_sided=alpha,power_target=goal,n_approx=n,n_balanced_15_cells=n15,n_per_cell=n15//15,planning_power=power(n15,eff)))
    return {'external_planning_dev_pairs':obs,'external_planning_effect':paired,'external_planning_sizes':plan}
def check(do_write=False):
    for name,rows in calc().items():
        f=EVAL/(name+'.csv')
        if do_write:table(f,rows)
        original=read(f);assert len(rows)==len(original)
        for a,b in zip(rows,original):
            assert all(str(v)==b[k] or np.isclose(float(v),float(b[k]),rtol=1e-9,atol=1e-10) for k,v in a.items())
if __name__=='__main__':check('--publish' in sys.argv)
