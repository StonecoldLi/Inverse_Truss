"""Join census predictions with the original frozen calibration levels. Graph-balanced report."""
from driver import *
import numpy as np,pandas as pd,collections
from core import graph,roles
def aggregate(P,methods,labels,identity):
    rows=[]
    for k in range(4):rows.extend(read(P/f'shard_{k}.csv'))
    assert len(rows)==len(set(r['g'] for r in rows))==30 and sum(int(r['m']) for r in rows)==53488
    for r in rows:
        g=r['g'];proof=obj(P/f'{g}.json')
        assert proof['source']==identity and sha(P/f'{g}.npy')==r['result_hash']==proof['predictions']
    receipt=obj('sensitivity/repeat.json');validate(receipt['outputs'])
    hist=pin_b('eval/thresholds.csv')
    cuts={}
    for f in (hist,'evaluation/thresholds.csv'):
        for r in read(f):
            k=r['method'],int(r['seed'])
            if k in methods and r['pool']=='dev':cuts[r['noise'],int(r['eval_fold']),k]=float(r['cut'])
    assert len(cuts)==len(methods)*6
    old=collections.defaultdict(set);direct=collections.defaultdict(set)
    for r in read(pin_a('private/cases.csv')):
        if int(r['g'])<25:continue
        old[r['g']].update(a for a in [r['member'],r['member2']] if a)
        if r['kind']=='single':direct[r['g']].add(r['member'])
    allow.add(B/'proxy/evaluation/legacy_members.csv')
    tags={s['tag']:g for g,s in split.items() if int(g)>=25}
    for r in read(pin_b('proxy/evaluation/legacy_members.csv')):
        if r['tag'] in tags:old[tags[r['tag']]].add(r['member'])
    assert sum(map(len,direct.values()))==180
    h=collections.defaultdict(list)
    for r in read('sensitivity/noise_graphs.csv'):
        if r['scope']=='healthy':h[r['noise'],r['method'],r['g']]=float(r['alarm'])
    vals=[];audit=[]
    for r in sorted(rows,key=lambda z:z['g']):
        g=r['g'];x=graph(g);m=int(r['m']);fo=int(r['fold']);des=int(split[g]['design'])
        ids=x['member_ids'];arr=np.load(P/f'{g}.npy',allow_pickle=False)
        keep=~np.isin(ids,list(old[g]));assert sum(~keep)==len(old[g])
        audit.append(dict(g=g,m=m,design=des,old_positions=len(old[g]),other=int(keep.sum()),excluded_ids='|'.join(sorted(old[g]))))
        for n,noise in enumerate(['main','fixed']):
            for di,d in enumerate([.10,.25]):
                for j,(name,method) in enumerate(zip(labels,methods)):
                    v=arr[n,di,:,j]
                    alarm=(v[:,0]>cuts[noise,fo,method])&(v[:,1]>0)
                    raw=np.any(v[:,2:5]==np.arange(m)[:,None],axis=1)
                    first=(v[:,5]==np.arange(m))&alarm
                    err=abs(v[:,6]-d)
                    loss=np.where(first,err,d+alarm*v[:,6])
                    for cond,slice0 in [('all',np.ones(m,bool)),('other',keep)]:
                        for role in roles:
                            ix=slice0&(x['member_role']==role)
                            assert ix.sum()>0
                            vals.append(dict(g=g,design=des,scale=split[g]['scale'],exposure=cond,noise=noise,d=d,role=role,
                                 method=name,n=int(ix.sum()),alarm=alarm[ix].sum(),raw=raw[ix].sum(),first=first[ix].sum(),
                                 top=int((alarm&raw&ix).sum()),mae_sum=err[first&ix].sum(),l1_sum=loss[ix].sum()))
    table(P/'exposure.csv',audit);table(P/'cells.csv',vals)
    t=pd.DataFrame(vals)
    for k in ('alarm','top','first','raw','mae_sum','l1_sum'):t[k+'_avg']=t[k]/t.n
    totals=[];compare=[];raw=[]
    for exposure,d0 in [('all',t[t.exposure=='all']),('other',t[t.exposure=='other']),('other_design_out',t[(t.exposure=='other')&(t.design==0)])]:
        for noise in ['main','fixed']:
            d=d0[d0.noise==noise]
            cols=['g','method']
            assert (d.groupby(cols).size()==6).all()
            graph_ids=sorted(d.g.unique())
            assert len(graph_ids)==(28 if exposure=='other_design_out' else 30)
            z=d.groupby(cols)[[k for k in d.columns if k.endswith('_avg')]].mean().reset_index()
            for name,frame in z.groupby('method'):
                q=d[d.method==name]
                a=frame.mean(numeric_only=True)
                false=np.mean([h[noise,name,g] for g in graph_ids]) if (noise,name,graph_ids[0]) in h else ''
                totals.append(dict(exposure=exposure,noise=noise,method=name,graphs=len(graph_ids),n=q.n.sum(),
                      raw_count=q.raw.sum(),alert_count=q.alarm.sum(),top_count=q.top.sum(),first_count=q['first'].sum(),
                      alarm=a.alarm_avg,raw=a.raw_avg,top_rate=a.top_avg,first_rate=a.first_avg,
                      after_alarm=a.top_avg/a.alarm_avg if a.alarm_avg>0 else '',
                      mae_hit=a.mae_sum_avg/a.first_avg if a.first_avg>0 else '',loss=a.l1_sum_avg,
                      false_rate_from_separate_repeat=false))
            idx=np.random.default_rng(cfg['bootstrap_seed']).integers(0,len(graph_ids),size=(cfg['bootstrap'],len(graph_ids)))
            for k in ['top_avg','first_avg','alarm_avg','l1_sum_avg']:
                matrix=z.pivot(index='g',columns='method',values=k)
                matrix['R3_mean']=matrix[[q for q in labels if q.startswith('R3_')]].mean(axis=1)
                for l,r in [('M3','A0'),('M3','P10'),('M3','U3'),('Role3','M3'),('A0','P10')]+[(u,v) for u in ['R3_11','R3_29','R3_47','R3_mean'] for v in ['M3','P10','A0','Simple','Role3']]:
                    delta=(matrix[l]-matrix[r]).values*(1 if k=='l1_sum_avg' else 100)
                    lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
                    compare.append(dict(exposure=exposure,noise=noise,metric=k,a=l,b=r,unit='L1' if k=='l1_sum_avg' else 'pp',
                        graphs=len(graph_ids),mean=delta.mean(),lo=lo,hi=hi,gain=int((delta>0).sum()),loss=int((delta<0).sum())))
            raw.extend([dict(**r,noise=noise,exposure=exposure) for r in z.to_dict('records')])
    table(P/'summary.csv',totals);table(P/'paired.csv',compare);table(P/'graphs.csv',raw)
    result=dict(g=30,m=sum(int(r['m']) for r in rows),other=sum(q['other'] for q in audit),obs=sum(int(r['observations']) for r in rows),
                replay=sum(int(r['paired_reference_rows']) for r in rows),max_replay_error=max(float(r['max_error']) for r in rows),
                inputs=identity,outputs=code('census/summary.csv census/graphs.csv census/paired.csv census/cells.csv census/exposure.csv'))
    dump(P/'receipt.json',result)
    return result
