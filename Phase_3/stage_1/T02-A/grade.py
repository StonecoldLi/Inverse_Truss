"""Offline scoring. Check the submitted predictions before reading truth or holdout."""
from run import *
from mechanics import *
import io
from collections import Counter
def codes(ids,ix):return '|'.join(ids[ix].tolist())
def main():
    sub=obj('submission.json')
    for file in [sub,obj('verification/generated.json'),obj('config.json')]:
        need(all(stamp(p)==h for p,h in file['files'].items()),'version')
    predictions=dict(np.load(D/'predictions.npz',allow_pickle=False))
    x=obj('visible/model.json');s=Structure(x)
    need(np.array_equal(s.ids,predictions['ids']),'ids')
    labels=read('labels/truth.csv')
    need([int(v['row']) for v in labels]==list(range(1,1010)) and sub['n']==1009,'sequence')
    idx={v:i for i,v in enumerate(s.ids)}
    raw=SRC.read_bytes();need(sha(raw)==obj('config.json')['source_sha'],'nominal')
    F3=np.load(io.BytesIO(raw),allow_pickle=False)['H__basis__S_half_F'].reshape(-1,1)
    base=s.lu.solve(F3[s.free])[s.pick,0]*1000
    def visible(i,d):
        return s.direct(i,d,F3)[s.pick,0]*1000 if i>=0 and d>0 else base
    rows=[];cross=[];errors=[];delta_dist=[];term=[]
    bound=.8/(1-.8*s.rho)
    need(min(1-.8*s.rho)>1e-8 and min(s.norm*bound)>1e-7,'offline domain validity')
    for j,y in enumerate(labels):
        d=float(y['d']);i=idx.get(y['member'],-1)
        alarm=bool(predictions['alarm'][j]);r=predictions['residual'][j]
        best=np.flatnonzero(predictions['best'][j]);top=np.flatnonzero(predictions['top'][j])
        rate=predictions['d_hat'][j]
        pred=int(best[0]) if alarm and len(best)==1 else -1
        estimate=rate[pred] if pred>=0 else 0.
        hit=alarm and pred==i and i>=0
        case=y['scope']
        d0=predictions['d0'][j]
        truth_ok=i in best if i>=0 else not alarm
        weak='healthy';d1='';alt='';other='';cos='';ratio='';diff='';margin=''
        if i>=0:
            # Independent, offline distance from the exact forward curve to each other candidate.
            target=s.T[i]*d/(1-s.rho[i]*d)
            a=np.maximum(0,np.minimum((s.T@target)/(s.norm*s.norm),bound))
            q=np.linalg.norm(target-a[:,None]*s.T,axis=1)
            dist_error=max(abs(q-r))
            delta_dist.append(dist_error)
            q[i]=np.inf
            d1=float(q.min())
            others=np.flatnonzero(q<=d1+1.e-7+1.e-10*d0)
            alt=codes(s.ids,others);other='|'.join(str(v) for v in (a[others]/(1+s.rho[others]*a[others])))
            cos='|'.join(str(v) for v in ((s.T[others]@s.T[i])/(s.norm[i]*s.norm[others])))
            ratio=d1/d0 if d0>0 else 0.
            margin=float(d1-1e-7-1e-10*d0)
            weak=('near_health' if d0<=1 else ('near_competitor' if d1<=1 else 'separated'))
            diff=abs(d-estimate) if hit else ''
            if not truth_ok or (margin>0 and not hit) or (hit and diff>1.e-6) or dist_error>1.e-7:
                errors.append((j+1,'localization'))
        elif alarm:errors.append((j+1,'false alarm'))
        l1=abs(d-estimate) if hit else d+estimate
        row=dict(row=j+1,scope=case,member=y['member'],role=y['role'],d=d,alarm=int(alarm),first_group=codes(s.ids,best),
            group_n=len(best),truth_in_group=int(truth_ok),top=codes(s.ids,top),top_n=len(top),unique_hit=int(hit),
            top_hit=int(alarm and 0<len(top)<=3 and i in top),refusal=int(alarm and len(top)==0),
            estimate=estimate if pred>=0 else '',d_abs_hit=diff,vector_l1=l1,
            valid_estimate=int(hit and diff<=1.e-6),D0=d0,D1=d1,D1_over_D0=ratio,nearest=alt,
            nearest_d=other,cosine=cos,best_residual=min(r),band=weak,elapsed_ms=predictions['ms'][j])
        rows.append(row)
        y3=visible(i,d);p3=visible(pred,estimate)
        true_delta=y3-base;new_delta=p3-base
        e0=np.linalg.norm(true_delta);err=np.linalg.norm(y3-p3);de=np.linalg.norm(true_delta-new_delta)
        cross.append(dict(row=j+1,scope=case,member=y['member'],d=d,accepted=int(pred>=0),hit=int(hit),
            reference_total_mm=np.linalg.norm(y3),reference_delta_mm=e0,healthy_total_err_mm=e0,healthy_delta_err_mm=e0,
            predicted_total_err_mm=err,predicted_delta_err_mm=de,improved=int(err<e0 and de<e0),
            weak_peak=int(np.max(abs(true_delta))<.01)))
        term.append(np.stack((base,y3,p3)))
    table('cases.csv',rows);table('verification/third_load.csv',cross)
    np.savez_compressed(D/'verification/third_load.npz',baseline_truth_prediction_mm=np.array(term))
    main=[r for r in rows if r['scope']=='main']
    table('distances.csv',sorted(main,key=lambda v:(v['d'],int(v['member']))))
    table('ambiguities.csv',[r for r in main if r['group_n']!=1 or r['band']!='separated'],list(rows[0]))
    table('interpolation.csv',[r for r in rows if r['scope']=='interpolation'])
    table('healthy.csv',[r for r in rows if r['scope']=='healthy'])
    table('verification/static_failures.csv',[dict(row=n,reason=r) for n,r in errors],['row','reason'])
    groups=[]
    for scope in ['main','interpolation','healthy']:
        for rate in (['all',.1,.25] if scope=='main' else ['all']):
            for role in (['all','upper_chord','lower_chord','web'] if scope!='healthy' else ['all']):
                g=[r for r in rows if r['scope']==scope and (rate=='all' or r['d']==rate) and (role=='all' or role==r['role'])]
                def count(key):return sum(r[key] for r in g)
                def band(key):return sum(r['band']==key for r in g)
                err=[r['d_abs_hit'] for r in g if r['unique_hit']]
                groups.append(dict(scope=scope,d=rate,role=role,n=len(g),alarms=count('alarm'),unique=count('unique_hit'),
                  top=count('top_hit'),group_ok=count('truth_in_group'),ties=sum(r['group_n']>1 for r in g),refusals=count('refusal'),
                  valid_estimates=count('valid_estimate'),hit_mae=np.mean(err) if err else '',hit_max=max(err) if err else '',
                  mean_l1=count('vector_l1')/len(g),sum_l1=count('vector_l1'),near_health=band('near_health'),
                  near_other_only=band('near_competitor'),separated=band('separated'),ms_median=np.median([r['elapsed_ms'] for r in g]),
                  ms_p95=np.percentile([r['elapsed_ms'] for r in g],95)))
    table('by_group.csv',groups)
    out=[]
    for section in ('main','interpolation','healthy'):
        for h in [0,1]:
            g=[v for v in cross if v['scope']==section and v['hit']==h]
            out.append(dict(scope=section,unique_hit=h,n=len(g),improved=sum(r['improved'] for r in g),no_gain=sum(1-r['improved'] for r in g),
               kept_healthy=sum(1-r['accepted'] for r in g),weak_damage_peak=sum(r['weak_peak'] for r in g if r['scope']!='healthy'),
               median_healthy_error_mm=np.median([r['healthy_total_err_mm'] for r in g]) if g else '',
               max_error_mm=max((r['predicted_total_err_mm'] for r in g),default='')))
    table('third_cross.csv',out)
    need(len(main)==672 and len({(r['member'],r['d']) for r in main})==672,'main')
    print(groups[0],groups[-2],out)
    return dict(errors=len(errors),submission=stamp('submission.json'),max_curve_diff=max(delta_dist),states=len(labels))

