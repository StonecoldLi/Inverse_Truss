"""Post-score checks using separately grouped tables and frozen inputs."""
from driver import *
import numpy as np,pandas as pd,collections
from scipy.special import ndtr
C=Path('checks')
def tab(p):
    return pd.read_csv(str(p)+'.csv',encoding='utf-8-sig',dtype={'g':str},float_precision='round_trip')
def name(df):
    return df.method+df.seed.map(lambda s:('_'+str(s)) if int(s) else '')
def thresholds():
    # Explicit single historical file, bound to T03-B original 892-file index.
    allow.add(B/'eval/calibration_keys.csv')
    logs=[]
    reg={(r['g'],r['row']):r for r in read(pin_a('private/cases.csv'))}
    for folder,glob,mode in [('original',pin_b('eval/calibration_keys.csv'),pin_b('eval/thresholds.csv')),
        ('new','evaluation/calibration.csv','evaluation/thresholds.csv')]:
        banks=collections.defaultdict(list)
        key=lambda q:tuple(q[v] for v in ['method','seed','pool','noise','eval_fold','cal_fold'])
        for q in read(glob):
            g=q['g'];y=reg[g,q['row']]
            assert y['pool']==q['pool'] and y['noise']==q['noise'] and y['kind']=='healthy'
            assert int(split[g]['fold'])==int(q['cal_fold'])==(int(q['eval_fold'])+1)%3
            banks[key(q)].append((g,q['row'],float(q['score'])))
        for r in read(mode):
            t=banks.pop(key(r));n=len(t);rank=(95*(n+1)+99)//100
            assert n==int(r['n'])==len(set((g,j) for g,j,v in t))
            assert rank==int(r['rank']) and (n in (32,36) if r['pool']=='held' else n==120)
            if r['pool']=='dev':assert len(set(g for g,j,v in t))==10
            score=np.partition([v for g,j,v in t],rank-1)[rank-1]
            diff=abs(score-float(r['cut']))
            assert diff<1e-9
            sel=r.get('selection',r.get('selection_dev_fold',''))
            if sel:assert int(sel)==(int(r['eval_fold'])+2)%3
            logs.append(dict(source=folder,**{k:r[k] for k in ['method','seed','pool','noise','eval_fold','cal_fold']},
                            n=n,rank=rank,threshold=score,error=diff))
        assert not banks
    assert len(logs)==732
    return logs
def main_stats():
    meta=tab('split').set_index('g')
    main=tab('evaluation/graph').query("pool=='dev' and scope=='primary'").copy()
    main['arm']=name(main)
    fresh=pd.concat([tab('risk/h'+str(i)) for i in range(3)],ignore_index=True)
    fresh['scale']=fresh.g.map(meta.scale)
    s=tab('census/graphs').query("exposure=='all'").merge(fresh,on=['g','noise','method'],validate='one_to_one')
    assert len(s)==len(fresh)==540
    frame=s.copy();frame['false_rate']=frame.fp/frame.n
    sub=main[['g','arm','noise','false_alarm','alarm','top_hit','hit']].rename(columns={'arm':'method'})
    frame=frame.merge(sub,on=['g','noise','method'],validate='one_to_one')
    assert len(frame)==540
    info=[]
    for keys,r in frame.groupby(['noise','method','scale']):
        n,m,sc=keys
        assert len(r)==6
        info.append(dict(noise=n,method=m,scale=sc,graphs=len(r),healthy_original=72,fp_original=r.false_alarm.sum(),
                   orig_n=72,alerts_original=r.alarm.sum(),top_original=r.top_hit.sum(),first_original=r.hit.sum(),
                   healthy_repeat=r.n.sum(),fp_repeat=r.fp.sum(),fp_rate_repeat=r.fp.sum()/r.n.sum(),
                   all_alarm=r.alarm_avg.mean(),all_top=r.top_avg.mean(),all_first=r.first_avg.mean(),
                   graph_fp_max=r.false_rate.max(),arg_max=r.sort_values('false_rate',ascending=False).iloc[0].g))
    controls=[]
    for (m,seed,k),r in tab('evaluation/controls').groupby(['method','seed','kind']):
        controls.append(dict(method=m,seed=seed,kind=k,n=len(r),listed=r.listed.sum(),unique=r.unique.sum(),
                       misses='|'.join(r.loc[r.unique==0,'g']+'r'+r.loc[r.unique==0,'row'].astype(str))))
    return info,controls,frame
def noise_effect(frame):
    m=tab('evaluation/graph').query("pool=='dev' and scope=='primary'").copy()
    m['arm']=name(m)
    boot=np.random.default_rng(20261222).integers(0,30,size=(2000,30))
    rep=tab('sensitivity/noise_graphs').query("scope=='primary'")
    output=[]
    for study,t,arm,metric,scale in [('sample',m,'arm','top_hit',1/12.),('sample_repeated',rep,'method','top',1.),
        ('all',frame,'method','top_avg',1.),('repeated_H0',frame,'method','false_rate',1.)]:
        z=t.pivot(index=['noise','g'],columns=arm,values=metric)*scale
        z['R3_mean']=z[['R3_11','R3_29','R3_47']].mean(1)
        for key in ('A0','P10','U3','M3','Role3','R3_11','R3_29','R3_47','R3_mean'):
            if key not in z:continue
            lhs=z.xs('fixed')[key].sort_index();rhs=z.xs('main')[key].sort_index()
            delta=(lhs-rhs).to_numpy()*100
            assert len(delta)==30 and np.all(np.isfinite(delta))
            ci=np.quantile(delta[boot].mean(1),[.025,.975])
            output.append(dict(source=study,method=key,graphs=30,main=rhs.mean(),fixed=lhs.mean(),delta_pp=delta.mean(),
                               lo=ci[0],hi=ci[1],plus=int(sum(delta>0)),minus=int(sum(delta<0))))
    return output
def rejoin():
    # Recompute all-rod results independently, per rod inverse class frequency, no grouping by cell.
    cuts={(q['noise'],q['eval_fold'],q['method']+('_'+q['seed'] if int(q['seed']) else '')):float(q['cut'])
          for p in [pin_b('eval/thresholds.csv'),'evaluation/thresholds.csv'] for q in read(p) if q['pool']=='dev'}
    output=[]
    used={q['g']:q['excluded_ids'].split('|') for q in read('census/exposure.csv')}
    totals=collections.defaultdict(list)
    for g in sorted(used):
        rec=obj('census/'+g+'.json')
        fp='census/'+g+'.npy';assert sha(fp)==rec['predictions']
        z=np.load(fp,allow_pickle=False)
        with np.load(pin_a('registry/'+g+'.npz'),allow_pickle=False) as data:
            r=data['member_role'];ids=data['member_ids']
        for grp,take in [('all',np.arange(len(r))),('other',np.flatnonzero(~np.isin(ids,used[g])))]:
            y,ix,cnt=np.unique(r[take],return_inverse=True,return_counts=True)
            assert len(y)==3 and min(cnt)>0
            weights=1./(6*cnt[ix])
            for j,noise in enumerate(('main','fixed')):
                for k,m in enumerate(rec['methods']):
                    pred=z[j,:,:,k][:,take]
                    alarm=(pred[:,:,0]>cuts[noise,split[g]['fold'],m])&(pred[:,:,1]>0)
                    listed=np.any(pred[:,:,2:5]==take[None,:,None],axis=2)
                    hit=listed&alarm
                    top1=(pred[:,:,5]==take[None,:])&alarm
                    assert np.all(top1<=hit)
                    d=np.array([.10,.25])[:,None]
                    l1=d+alarm*pred[:,:,6]-2*top1*np.minimum(pred[:,:,6],d)
                    calc=[2*len(take),int(alarm.sum()),int(hit.sum()),int(top1.sum())]+[np.sum(e*weights[None,:]) for e in [alarm,hit,top1,listed,l1]]
                    totals[grp,noise,m].append(calc)
                    if grp=='other' and split[g]['design']=='0':totals['other_design_out',noise,m].append(calc)
    for q in read('census/summary.csv'):
        key=q['exposure'],q['noise'],q['method']
        a=np.array(totals.pop(key))
        assert len(a)==int(q['graphs'])
        assert np.all(a[:,:4].sum(axis=0)==[int(q[k]) for k in ['n','alert_count','top_count','first_count']])
        delta=max(abs(a[:,4:].mean(0)-[float(q[k]) for k in ['alarm','top_rate','first_rate','raw','loss']]))
        assert delta<1e-11
        output.append(dict(exposure=key[0],noise=key[1],method=key[2],max_diff=delta))
    assert len(output)==54 and not totals
    return output
def compute():
    validate(obj('sensitivity/repeat.json')['outputs']);validate(obj('census/receipt.json')['outputs'])
    validate(obj('risk/receipt.json')['outputs'])
    validate({'evaluation/'+k+'.csv':v for k,v in obj('evaluation/receipt.json')['outputs'].items()})
    logs=thresholds()
    info,ctrl,frame=main_stats()
    diff=noise_effect(frame)
    res=rejoin()
    for dest,rows in [('thresholds',logs),('controls',ctrl),('scale',info),('census',res),('precision',diff)]:
        table(C/(dest+'.csv'),rows)
    out=dict(cuts=len(logs),calibration_records=sum(r['n'] for r in logs),worst_cut=max(q['error'] for q in logs),
        census_recomputed=len(res),census_error=max(r['max_diff'] for r in res),controls=sum(r['n'] for r in ctrl),
        inputs=code('contrasts.py display.py risk/receipt.json census/receipt.json evaluation/receipt.json sensitivity/repeat.json'),
        outputs=code('checks/thresholds.csv checks/controls.csv checks/scale.csv checks/census.csv checks/precision.csv'))
    dump(C/'contrast.json',out)
    return out
