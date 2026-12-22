"""Offline information budget. This is a relaxation, not an attainable detector."""
from driver import *
from core import *
from scipy.special import ndtr,ndtri
from scipy.optimize import minimize_scalar
import collections
def dual(D,w,G,alpha):
    # Cost is averaged over the two amplitudes; w occurs once per amplitude.
    assert np.isclose(w.sum(),2*G)
    logw=np.log(w)
    def calc(v,detail=False):
        lam=np.exp(v)
        ix=D>1.e-11
        s=(logw[ix]-v)/D[ix]
        cdf0=ndtr(s-D[ix]/2);cdf1=ndtr(s+D[ix]/2)
        small=np.maximum(w[~ix]-lam,0.)+w[~ix]*D[~ix]/np.sqrt(2*np.pi)
        val=3*alpha*lam+(np.maximum(0.,w[ix]*cdf1-lam*cdf0).sum()+small.sum())/(2*G)
        if not detail:return val
        used=(cdf0.sum()+sum(w[~ix]>lam))/(2*G)
        return dict(lambda_star=lam,upper=min(val+1e-12,1.),avg_relaxed_cost=used,available_budget=alpha*3)
    opt=minimize_scalar(calc,bounds=(-32.,7.),method='bounded',options={'xatol':1e-12})
    assert opt.success
    return calc(opt.x,True)
def main():
    src=obj('evaluation/receipt.json');assert sha('evaluation/cases.csv')==src['outputs']['cases']
    selection=collections.defaultdict(set)
    for r in read(pin_a('private/cases.csv')):
        if r['kind']=='single' and r['pool']=='dev':selection[r['g']].add(int(r['i']))
    assert len(selection)==30 and all(len(z)==6 for z in selection.values())
    registered={(r['g'],r['noise'],r['member'],float(r['d'])):float(r['true_norm']) for r in read(pin_a('checks/offline_only.csv'))}
    row=[];bulk=collections.defaultdict(list);worst=0.;count=0
    for g,subset in sorted(selection.items()):
        x=graph(g);m=len(x['T'])
        for noise,sc in [('main',np.sqrt(2)*x['sigma']),('fixed',np.full(2,np.sqrt(2)*.01))]:
            t,a=signal(x,sc)
            for scope,levels in [('primary',cfg['levels']),('strong',cfg['stress_levels'])]:
                ab=np.asarray(levels);snr=np.sqrt(a)[:,None]*ab/(1-x['rho'][:,None]*ab)
                for i in subset:
                    for j,d in enumerate(levels):
                        ref=registered[g,noise,x['member_ids'][i],d]
                        worst=max(worst,abs(ref-snr[i,j]));count+=1
                for name,ix in [('six_drawn',np.array(sorted(subset))),('all_by_class',np.arange(m))]:
                    D=snr[ix].ravel()
                    w=np.exp(prior(x)[ix])/m if name=='all_by_class' else np.full(6,1./6)
                    assert abs(w.sum()-1.)<1e-11
                    w=np.repeat(w,2)
                    r=dual(D,w,1,.05)
                    row.append(dict(g=g,scale=split[g]['scale'],population=name,noise=noise,scope=scope,m=len(ix),**r,
                         weight_D0_le_one=w[D<=1].sum()/2,known_direction_power=np.dot(w,ndtr(D+ndtri(.05)))/2))
                    bulk[name,noise,scope].append((D,w))
    assert count==1440 and worst<1.e-6,(count,worst)
    totals=[]
    for (name,noise,scope),lst in bulk.items():
        D,w=[np.concatenate(a) for a in zip(*lst)]
        for alpha in [.01,.05,.10,1.]:
            r=dual(D,w,30,alpha)
            # A feasible equal budget allocation must lie below any dual bound.
            p0=min(1.,3.*alpha*30*2/len(w))
            lower_ref=np.average(ndtr(ndtri(p0)+D),weights=w)
            assert lower_ref<=r['upper']+1.e-8
            totals.append(dict(population=name,noise=noise,scope=scope,alpha=alpha,n_graph=30,state_count=len(w),**r,
                         mean_per_graph_bound_05=np.mean([q['upper'] for q in row if (q['population'],q['noise'],q['scope'])==(name,noise,scope)]),
                         weight_D0_le_one=w[D<=1].sum()/60.,known_direction_power_at_05=np.average(ndtr(D+ndtri(.05)),weights=w)))
    table('sensitivity/upper_graph.csv',row);table('sensitivity/upper.csv',totals)
    # Degenerate no-signal library with equal position prior has bound 3*alpha/m.
    unit=dual(np.zeros(800),np.full(800,1/400.),1,.05)['upper']
    assert abs(unit-3*.05/400)<1.e-8,unit
    val=dict(max_registered_D0_error=worst,matched=count,zero_signal_upper_400=unit,states=len(row),
             code=code('ceiling.py core.py run.py sensitivity_plan.md evaluation/receipt.json'))
    dump('sensitivity/upper.json',val)
    print([(s['population'],s['noise'],s['scope'],s['upper']) for s in totals if s['alpha']==.05])
    return val
