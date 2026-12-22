"""Regression tests and diagnostics against the frozen first release. No model execution."""
from common import *
from zipfile import ZipFile
from collections import Counter
import io
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from report import valid_estimate
from observations import inference

def compare_tables():
    # Exercise the exact endpoints, adjacent values, misses and genuine out-of-range values.
    hi=np.nextafter(.8,np.inf)
    tests=[(0.,True,True),(.8,True,True),(hi,True,True),(np.nextafter(hi,np.inf),True,False),
        (-1e-12,True,False),(.800001,True,False),(np.nan,True,False),(np.inf,True,False),(.8,False,False)]
    for rate,hit,want in tests:need(bool(valid_estimate(hit,rate))==want,'endpoint')
    before=obj('revision/prior.json');changes=[];summary=[]
    need(hashfile(before['archive'])==before['sha256'],'original archive')
    for f in ('nn/model.pt','nn/trained.json','nn/train.csv','nn/inference.json','pins.json','private/cases.csv',
              'evaluation/submission.json','evaluation/anonymous.csv','evaluation/thresholds.csv','evaluation/calibration_keys.csv',
              'evaluation/paired.csv','evaluation/paired_keys.csv','evaluation/misses.csv','failures.csv'):
        need(hashfile(f)==before['files'][f],f)
    with ZipFile(before['archive']) as archive:
        for f,n in [('evaluation/cases.csv',18),('results.csv',2),('evaluation/scale.csv',4),('evaluation/graphs.csv',16),
                    ('evaluation/strata.csv',13),('evaluation/by_rate.csv',6)]:
            iscase=f=='evaluation/cases.csv'
            old=archive.read(f)
            need(sha(old)==before['files'][f],f)
            a=csv.DictReader(io.StringIO(old.decode('utf-8-sig')))
            b=read(f);modified=0;bad_old=0;bad_new=0;count=0
            for p,q in zip(a,b):
                count+=1
                diff={k for k in q if p[k]!=q[k]}
                need(p.keys()==q.keys() and diff<={'valid','valid_rate'},(f,count,diff))
                if iscase:
                    if diff:
                        need(p['valid']=='False' and q['valid']=='True' and q['hit']=='True' and float(q['rate'])==hi and
                             q['method']=='A0' and q['pool']=='dev' and q['scope']=='strong' and float(q['d'])==.8,(f,count))
                        i=int(q['i']);x=load('registry/'+q['g']+'.npz');y=inference(q['g'],x)
                        j=int(q['row']);sig=np.sqrt(2)*y['sigma_mm'][j]
                        observed=y['delta_mm'][j]/sig;t=x['T'][i]/sig;rho=x['rho'][i]
                        raw=float(np.sum(t*observed)/np.sum(t*t))
                        bound=.8/(1-.8*rho)
                        need(raw>=bound and bound/(1+rho*bound)==hi,(f,count,raw,bound))
                        changes.append(dict(g=q['g'],row=j,member=q['member'],noise=q['noise'],stratum=q['stratum'],
                            rate=q['rate'],true_d=q['d'],raw_coefficient=raw,bound=bound,ulp_above=1,old_valid=0,new_valid=1))
                else:
                    bad_old+=int(int(p['valid'])<int(p['err05']))
                    bad_new+=int(int(q['valid'])<int(q['err05']))
                    need(int(q['err05'])<=int(q['valid'])<=int(q['hit']) and
                         abs(float(q['valid_rate'])-int(q['valid'])/int(q['n']))<1e-14,(f,count))
                modified+=int(bool(diff))
            need(next(a,None) is None and len(b)==count and modified==n and not bad_new,(f,modified))
            summary.append(dict(file=f,rows=count,rows_changed=modified,other_fields_changed=0,
                valid_lt_err05_before=bad_old if not iscase else '',valid_lt_err05_after=bad_new if not iscase else ''))
    need(len(changes)==18 and len({(r['g'],r['member']) for r in changes})==13,'unique rods')
    table('revision/valid_changes.csv',changes);table('revision/changes.csv',summary)
    return dict(corrected=len(changes),boundary_tests=len(tests))

def diagnose(c,a):
    dev=a[(a.pool=='dev')&a.scope.isin(['healthy','primary','strong'])]
    split=pd.read_csv('split.csv',dtype={'g':str},float_precision='round_trip')
    rows=[];pergraph=[]
    for (ns,m,scope),q in dev.groupby(['noise','method','scope']):
        h=q.groupby('g').agg(mean=('score','mean'),sd=('score','std'),alarm=('alarm','sum'),n=('score','size')).reset_index()
        h=h.merge(split[['g','sigma_C06','scale']],on='g',validate='one_to_one')
        h['sigma_input']=.01 if ns=='fixed' else h.sigma_C06
        h['noise']=ns;h['method']=m;h['scope']=scope
        pergraph.append(h)
        def corr(s):
            return float(h['mean'].corr(np.log(s/.01))) if s.nunique()>1 else ''
        sd=float(h['mean'].std());within=float(h.sd.median())
        rows.append(dict(noise=ns,scope=scope,method=m,n=len(q),alarm=int(q.alarm.sum()),alarm_graphs=int(sum(h.alarm>0)),
            between_sd=sd,median_within_sd=within,ratio=sd/within if within else '',corr_input_sigma=corr(h.sigma_input),
            corr_nominal_sigma=corr(h.sigma_C06),mean_score=q.score.mean(),first_rate_mean=q.rate.mean(),top3=int(q.top_hit.sum())))
    table('revision/graph_effect.csv',rows)
    pd.concat(pergraph).to_csv(path('revision/graph_scores.csv'),index=False,encoding='utf-8-sig')
    fit=c[(c.kind=='single')&(c.pool=='fit')]
    ix=pd.read_csv('checks/draws.csv',dtype={'g':str})
    used=fit.merge(ix[['g','row','step']],on=['g','row'],validate='one_to_many')
    need(len(fit)==1800 and len(used)==300,'draws')
    by=used.groupby('step').member.nunique()
    q=dev[(dev.noise=='main')&(dev.scope=='primary')]
    b=q[q.method=='B'];controls={}
    for m in ('Mask','Shuffle'):
        x=b.merge(q[q.method==m],on=['g','row'],validate='one_to_one')
        controls[m]=dict(n=len(x),alarm_agree=int((x.alarm_x==x.alarm_y).sum()),
            raw_first_agree=int((x.first_x==x.first_y).sum()),both_issued=int((x.issued_x&x.issued_y).sum()),
            same_issued=int((x.issued_x&x.issued_y&(x.first_x==x.first_y)).sum()))
    plus=dev[(dev.noise=='fixed')&(dev.scope=='strong')&(dev.method=='Bplus')&(dev.top_hit==1)]
    plus[['g','row','tag','d','member','score','cut','predicted_top']].to_csv(path('revision/bplus_hits.csv'),index=False,encoding='utf-8-sig')
    dump('revision/diagnostics.json',dict(fit_single_n=len(fit),fit_single_mean=fit.d.mean(),drawn_single_n=len(used),
        drawn_single_mean=used.d.mean(),steps_reusing_rod=int((by<3).sum()),B_raw_first_mean=b.rate.mean(),controls=controls))
    # Paired noise intentionally couples amplitudes. Measure the residual cross-row shortcut separately.
    probes=[];collisions=[]
    for g,x in c.groupby('g'):
        obs=load('replay/'+g+'.npz')
        for pool,ns in ([('fit','main'),('held','main')] if int(g)<25 else [('dev','main'),('dev','fixed')]):
            q=x[(x.pool==pool)&(x.noise==ns)&x.kind.isin(['healthy','single'])]
            if pool!='fit':q=q[q.d.isin([0.,.1,.25])]
            q=q.reset_index(drop=True)
            raw=obs['delta_mm'][q.row]
            scale=obs['sigma_mm'][q.row]
            a=(raw/(np.sqrt(2)*scale[:,None,:])).reshape(len(q),-1)
            distances=cdist(a,a);np.fill_diagonal(distances,np.inf)
            indices=np.argmin(distances,axis=1)
            nearest=distances.min(axis=1);same=q.group.to_numpy()==q.group.to_numpy()[indices]
            noisy32=[v.tobytes() for v in raw.astype('f4')];freq=Counter(noisy32)
            duplicates=[i for i,k in enumerate(noisy32) if freq[k]>1]
            for k in duplicates:
                u=q.iloc[k];collisions.append(dict(g=g,row=u.row,pool=pool,noise=ns,member=u.member,d=u.d,
                                   sampled=int(((ix.g==g)&(ix.row==u.row)).sum())))
            for kind in ('single','healthy'):
                z=q.kind==kind
                probes.append(dict(g=g,pool=pool,noise=ns,kind=kind,n=int(z.sum()),same_group_nearest=int(same[z].sum()),
                    fp64_unique=len({t.tobytes() for t in raw[z]}),fp32_equal_rows=sum(z[k] for k in duplicates),
                    median_nearest=float(np.median(nearest[z]))))
    table('revision/paired_probe.csv',probes)
    table('revision/fp32_equal.csv',collisions,fields=['g','row','pool','noise','member','d','sampled'])

def reconcile(c,a):
    record=compare_tables()
    diagnose(c,a)
    return record
