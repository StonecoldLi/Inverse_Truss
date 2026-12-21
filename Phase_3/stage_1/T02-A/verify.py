"""Independent reductions of the frozen submission, direct FE check of all nearest alternatives."""
from run import *
from mechanics import *
from collections import Counter
from itertools import product
def main():
    c=obj('config.json');gen=obj('verification/generated.json');sub=obj('submission.json')
    for v in (c,gen,sub):
        need(all(stamp(p)==h for p,h in v['files'].items()),'frozen data')
    need(c['timestamp']<gen['at']<sub['submitted'],'sequence')
    src=obj('visible/model.json')
    need(physical(src)==c['approved'],'physical registration')
    pred=dict(np.load(D/'predictions.npz',allow_pickle=False))
    cases=read('cases.csv');q=read('verification/load_keys.csv')
    main=[r for r in cases if r['scope']=='main']
    control=[r for r in cases if r['scope']=='healthy']
    interp=[r for r in cases if r['scope']=='interpolation']
    ids=list(src['member_ids']);s=Structure(src)
    refkeys=set(product(ids,[.1,.25]))
    need(len(main)==672 and set((r['member'],float(r['d'])) for r in main)==refkeys,'main grid')
    need(len(interp)==336 and {r['member'] for r in interp}==set(ids) and all(.10<float(r['d'])<.25 for r in interp),'interp')
    need(len(control)==1 and control[0]['alarm']=='0','health')
    need(len(q)==2018 and {(int(r['row']),r['load']) for r in q}==set(product(range(1,1010),loads)),'loads')
    need(len([r for r in q if r['scope']=='main'])==1344 and all(r['passed']=='1' for r in q),'responses')
    obs=obj('visible/observations.json')
    z=((np.array(obs['current'])-np.array(obs['baseline']))/s.scale).reshape(-1,144)
    score=np.linalg.norm(z,axis=1)
    need(np.allclose(score,pred['d0'],rtol=0,atol=1e-12),'D0')
    freq=Counter();near=[];ties=0;cutoffs=[]
    for j,r in enumerate(cases):
        v=pred['residual'][j];tol=c['tau_abs']+c['tau_rel']*score[j]
        healthy=score[j]-v.min()<=tol
        best=np.flatnonzero(v-v.min()<=tol)
        need(healthy==(r['scope']=='healthy') and bool(pred['alarm'][j])!=healthy,'alarm')
        if healthy:
            need(not pred['best'][j].any() and not pred['top'][j].any(),'healthy ranking')
            continue
        i=ids.index(r['member']);d=float(r['d'])
        order=np.argsort(v)
        need(i in best and set(best)==set(np.flatnonzero(pred['best'][j])),'equivalence set')
        if len(best)>1:ties+=1
        # Only complete groups can fit within the three-member budget.
        pos=0
        while pos<3:
            end=int(np.searchsorted(v[order],v[order[pos]]+tol,side='right'))
            if end>3:break
            pos=end
        need(set(order[:pos])==set(np.flatnonzero(pred['top'][j])),'top3 complete groups')
        if pos<3:
            cutoffs.append(dict(row=j+1,scope=r['scope'],truth=ids[i],d=d,kept=r['top'],
                 withheld='|'.join(ids[k] for k in order[pos:end]),difference=v[order[end-1]]-v[order[pos]],tolerance=tol))
        need(abs(pred['d_hat'][j,i]-d)<1e-6 and abs(float(r['estimate'])-d)<1e-6,'amplitude')
        if r['scope']!='main':continue
        b=int(order[1])
        need(ids[b]==r['nearest'] and b!=i,'nearest')
        e=float(r['nearest_d'])
        direct=s.direct(b,e)
        dist=np.linalg.norm(np.array(obs['current'][j])/s.scale-direct[s.pick]*1000/s.scale)
        err=abs(dist-float(r['D1']))
        need(err<=tol,'nearest direct refit')
        a=e/(1-s.rho[b]*e)
        derivative=abs((z[j]-a*s.T[b])@(s.T[b]/s.norm[b]))
        need(0<e<.8 and derivative<=tol,'nearest stationarity')
        near.append(dict(row=j+1,member=ids[i],d=d,other=ids[b],d_other=e,direct_D1=dist,
                         distance_error=err,projected_residual=derivative,limit=tol,passed=1))
        freq[(r['role'],d)]+=1
    table('verification/nearest_direct.csv',near)
    table('verification/budget_ties.csv',cutoffs,['row','scope','truth','d','kept','withheld','difference','tolerance'])
    need(not ties,'check status')
    state3=read('verification/third_load.csv')
    arrays=np.load(D/'verification/third_load.npz')['baseline_truth_prediction_mm']
    need(arrays.shape==(1009,3,72) and len(state3)==1009,'third rows')
    h,t,p=arrays.transpose(1,0,2)
    for j,r in enumerate(state3):
        need(int(r['row'])==j+1 and r['scope']==cases[j]['scope'] and r['member']==cases[j]['member'],'holdout link')
        for k,a in [('healthy_total_err_mm',t[j]-h[j]),('predicted_total_err_mm',t[j]-p[j]),
                    ('predicted_delta_err_mm',(t[j]-h[j])-(p[j]-h[j]))]:
            need(abs(float(r[k])-np.linalg.norm(a))<1e-12,'holdout distance')
    ref=dict(np.load(D/'verification/reference.npz'))
    for k in 'UNR':
        need(ref[k].shape[:3]==(9,2,2),'shape')
    sample=read('selection.csv');selected=[r['member'] for r in sample]
    need(selected==list(ref['members']) and len(set(selected))==9,'sample')
    for r in main:
        if r['member'] not in selected:continue
        u=ref['U'][selected.index(r['member']),[.1,.25].index(float(r['d']))][:,s.free[s.pick]].T*1000
        need(np.linalg.norm(u-np.array(obs['current'][int(r['row'])-1]))<1e-8,'crosscheck source')
    lr=read('layout.csv')
    need(len(lr)==72 and [r['node'] for r in lr]==src['sensors'] and all(int(r['dof'])==s.free[s.pick[i]] for i,r in enumerate(lr)),'sensors')
    perm=read('verification/permutation.csv')
    need(len(perm)==1009 and all(r['passed']=='1' for r in perm),'permutation')
    for key in ('primary','permuted'):
        report=obj('logs/worker_'+key+'.json')
        need([r for r,ok in report['opens'] if ok]==['mechanics.py'] and
             all('mechanics.' in r and r.endswith('.pyc') for r,ok in report['opens'] if not ok),'worker access')
        need(all(t['num_threads']==1 for k in ['threads_before','threads_after'] for t in report[k]),'threads')
        need(report['candidate_checks']==339024 and len(report['negative'])==13 and report['artificial_ties']==3,'tests')
    agg=read('by_group.csv')
    rates=[r for r in agg if r['scope']=='main' and r['role']!='all' and r['d']!='all']
    equal=dict(n_cells=len(rates),mae=np.mean([float(v['hit_mae']) for v in rates]),
         top1=np.mean([float(v['unique'])/int(v['n']) for v in rates]),top3=np.mean([float(v['top'])/int(v['n']) for v in rates]))
    rows=[]
    for i in range(336):
        group=sorted([r for r in main if r['member']==ids[i]],key=lambda r:r['d'])
        rows.append(dict(member=ids[i],role=src['member_role'][i],rho=s.rho[i],den_80=1-.8*s.rho[i],
              template_norm=s.norm[i],near_zero=int(s.norm[i]*.8/(1-.8*s.rho[i])<=1e-7),
              healthy_N_C06=s.N[i,0],healthy_N_WX=s.N[i,1],visible_flexibility_m_N=np.linalg.norm(s.V[s.pick,i]),
              D0_10=group[0]['D0'],D1_10=group[0]['D1'],D0_25=group[1]['D0'],D1_25=group[1]['D1']))
    table('verification/templates.csv',rows)
    evidence=dict(main=len(main),direct_nearest_checks=len(near),max_distance_error=max(v['distance_error'] for v in near),
              max_stationarity=max(v['projected_residual'] for v in near),equal_role_rate=equal,
              minimum_D1=min(float(v['D1']) for v in main),maximum_residual=max(float(v['best_residual']) for v in main),
              min_d_other=min(v['d_other'] for v in near),max_d_other=max(v['d_other'] for v in near),ties=ties,
              main_candidates=672*336,max_direct_error_m=max(float(r['rank1_error_m']) for r in q if r['scope']=='main'),
              max_balance=max(float(r['equilibrium']) for r in q if r['scope']=='main'),
              peak_under_001_10=sum(max(float(u['peak_Z_mm']) for u in q if u['row']==r['row'])<.01 for r in main if r['d']=='0.1'))
    dump('verification/checks.json',evidence)
    print(evidence)
    return evidence

