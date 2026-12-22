"""Offline explanation only. Neither true-pair distances nor the follow-up L1 solver affect inference."""
from driver import *
from core import *
from fem import Model
from pairs import joint,combine,predict,joint_menu,allpairs
from sparse_methods import choose
from scipy.optimize import minimize
from collections import defaultdict
import pandas as pd
def qp(t,a,y,rho):
    # Independent bounded convex optimization, followed by active-set polishing.
    norms=np.sqrt(a);mask=norms>1.e-9
    U=np.divide(t,norms[:,None],where=mask[:,None],out=np.zeros_like(t))
    cap=norms/(1.25-rho);cap[~mask]=0
    top=max(0.,float(np.max(U@y)));lam=.35*top
    def loss(c):
        res=U.T@c-y
        return .5*(res@res)+lam*c.sum(),U@res+lam
    r=minimize(loss,np.zeros(len(t)),method='L-BFGS-B',jac=True,bounds=list(zip(np.zeros(len(t)),cap)),
               options={'gtol':1.e-11,'ftol':1.e-15,'maxiter':10000,'maxcor':30})
    c=np.clip(r.x,0,cap)
    def violation(c):return np.clip(c-loss(c)[1],0,cap)-c
    pre=np.max(abs(violation(c)))/max(1.,top)
    for u in range(200):
        s=violation(c)
        if np.max(abs(s))<1e-10*max(1.,top):break
        active=np.flatnonzero(((c>0)&(c<cap))|(abs(s)>1e-9*max(1.,top)))
        M=U[active];grad=loss(c)[1][active]
        dz=np.linalg.lstsq(M@M.T,-grad,rcond=1e-13)[0]
        cand=c.copy();cand[active]=np.clip(c[active]+dz,0,cap[active])
        if loss(cand)[0]<=loss(c)[0]+1e-12 and np.max(abs(violation(cand)))<np.max(abs(s)):c=cand
        else:
            v=int(np.argmax(abs(s)));c[v]+=s[v]
    kkt=np.max(abs(violation(c)))/max(1.,top)
    assert kkt<1.e-7,kkt
    return choose(c,project(a,t@(y-U.T@c),rho)[2]),pre,kkt,r.nit,r.success
def main():
    src=obj('evaluation/receipt.json');assert sha('evaluation/cases.csv')==src['outputs']['cases']
    assert sha('pred/pair.csv')==obj('pred/pair.json')['sha']
    failed=[r for r in read('pred/pair.csv') if r['converged']=='0']
    assert len(failed)==15
    failed={(r['g'],r['row'],r['method']):r for r in failed}
    pairs=defaultdict(list);cases={}
    for q in read(pin_a('private/cases.csv')):
        cases[q['g'],q['row']]=q
        if q['pool']=='dev' and q['kind']=='pair':pairs[q['g']].append(q)
    mainrec={(q['g'],q['row'],q['method']):q for q in read('evaluation/cases.csv') if q['method'].startswith('JL1_')}
    by=defaultdict(list)
    for g,j,m in failed:
        if m=='JL1_B':by[g].append(j)
    post=[];fix=[];timing=[]
    for g in sorted(set(by)|set(pairs)):
        start=clock()
        x=graph(g);v=load_y(g,x);model=Model(x,True)
        fac=(model.k,model.H,model.V,model.N)
        for j in by[g]:
            y,sc=obs(v,int(j));t,a=signal(x,sc)
            tic=clock()
            ids,pre,kkt,steps,good=qp(t,a,y,x['rho'])
            ms=duration(tic)
            out=joint_menu(x,t,y,sc,fac,'L1',ids,allpairs(ids),ms,{})
            truth=cases[g,j]
            true=set(q for q in (truth['member'],truth['member2']) if q)
            for q in out:
                prev=failed[g,j,q['method']]
                test=mainrec.get((g,j,q['method']))
                cut=float(test['cut']) if test else np.nan
                alarm=bool(test and q['score']>cut and q['tol_ok'])
                fix.append(dict(g=g,row=j,pool=truth['pool'],kind=truth['kind'],noise=truth['noise'],method=q['method'],
                    kkt_old=prev['kkt'],lbfgsb_steps=steps,lbfgsb_ok=int(good),kkt_lbfgsb=pre,kkt_polished=kkt,
                    same_ten=int(set(prev['screen'].split('|'))==set(q['screen'].split('|'))),
                    old_top=prev['top'],check_top=q['top'],old_score=prev['score'],check_score=q['score'],original_threshold=cut,
                    above_original=int(alarm),would_hit=int(alarm and bool(true) and true<=set(q['top'].split('|'))),solver_ms=ms))
        for q in pairs[g]:
            j=int(q['row']);i,k=int(q['i']),int(q['j']);d,e=float(q['d']),float(q['d2'])
            y,sc=obs(v,j);t,a=signal(x,sc)
            pack=combine(x,fac,np.array([[i,k]]),sc)
            actual=predict(pack,d/(1-pack[4]*d),e/(1-pack[5]*e))[0]
            err=np.max(abs((model.direct((i,k),(d,e))/sc).ravel()-actual))
            assert err<1e-6,err
            c,_,_,_=project(a,t@actual,x['rho'])
            curve=np.linalg.norm(actual-t*c[:,None],axis=1)
            rc=np.linalg.norm(actual-np.stack([t[i]*d/(1-x['rho'][i]*d),t[k]*e/(1-x['rho'][k]*e)]),axis=1)
            fit,ds=joint(y,pack)
            c,_,gain,_=project(a,t@y,x['rho'])
            best=float(np.max(gain));true_gain=float(y@y-fit[0]**2)
            tau=np.log(len(y))+2*np.log(10.)
            post.append(dict(g=g,row=j,noise=q['noise'],a=q['member'],b=q['member2'],d=d,e=e,
                D_pair=np.linalg.norm(actual),D_nearest_single=curve.min(),nearest_member=x['member_ids'][np.argmin(curve)],
                D_second_given_dominant=min(rc),D_if_remove_a=rc[1],D_if_remove_b=rc[0],direct_err=err,
                known_pair_fit_a=ds[0,0],known_pair_fit_b=ds[0,1],best_single_gain=best,true_pair_gain=true_gain,
                margin_vs_best=true_gain-best,beats_orig=int(true_gain>best+tau),beats_n=int(true_gain>best+np.log(len(y))),
                beats_aic=int(true_gain>best+2),beats_zero=int(true_gain>best)))
        timing.append(dict(g=g,n=len(pairs[g]),failed_inputs=len(by[g]),seconds=clock()-start))
        del model,fac
    assert len(post)==240
    table('checks/pair_oracle.csv',post);table('checks/l1_secondary.csv',fix)
    table('checks/time.csv',timing)
    summary=[]
    for noise in ['main','fixed']:
        t=pd.DataFrame([r for r in post if r['noise']==noise])
        summary.append(dict(noise=noise,n=len(t),signal_le_1=sum(t.D_pair<=1.),nearest_single_le_1=sum(t.D_nearest_single<=1.),
            median_D_pair=t.D_pair.median(),median_nearest=t.D_nearest_single.median(),second_le_one=sum(t.D_second_given_dominant<=1.),
            better_zero=t.beats_zero.sum(),better_orig=t.beats_orig.sum(),better_n=t.beats_n.sum(),better_2=t.beats_aic.sum(),
            max_direct=t.direct_err.max()))
    table('checks/pair_summary.csv',summary)
    unreported=[]
    for q in read('evaluation/calibration.csv'):
        k=q['g'],q['row'],q['method']
        if k not in failed:continue
        h=next(r for r in fix if (r['g'],r['row'],r['method'])==k)
        group=[float(z['score']) if z['g']!=q['g'] or z['row']!=q['row'] else h['check_score']
              for z in read('evaluation/calibration.csv') if all(z[a]==q[a] for a in ('method','noise','pool','eval_fold'))]
        original=next(float(r['cut']) for r in read('evaluation/thresholds.csv') if all(r[a]==q[a] for a in ('method','noise','pool','eval_fold')))
        new=sorted(group)[int(np.ceil(.95*(len(group)+1)))-1]
        unreported.append(dict(**q,old_cut=original,alternate_cut=new))
    if unreported:table('checks/l1_calibration.csv',unreported)
    result=dict(rows=len(post),failed_l1=len(fix),affected_thresholds=len(unreported),
               calibration_changed=sum(abs(q['old_cut']-q['alternate_cut'])>1e-8 for q in unreported),check_hit=sum(q['would_hit'] for q in fix),
               kkt_max=max(q['kkt_polished'] for q in fix),code=code('spot.py run.py sparse_methods.py core.py pairs.py fem.py evaluation/receipt.json'))
    dump('checks/proof.json',result)
    print(summary,result)
    return result
