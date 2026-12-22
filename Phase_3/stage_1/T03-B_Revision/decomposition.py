"""Decision vs order. Descriptive only, no changed threshold or model."""
from driver import *
import numpy as np,pandas as pd
from collections import defaultdict
P=Path('checks')
def compare(delta,rows,k,g,noise,data,w,ids=None):
    pairs=[('M3','A0'),('M3','P10'),('Role3','M3')]+[(u,v) for u in ('R3_11','R3_29','R3_47') for v in ('M3','Role3')]
    assert abs(sum(w)-1)<1e-9
    for u,v in pairs:
        a,l=data[u];b,m=data[v]
        gain=a*l;loss=b*m
        gate=(a-b)*(l+m)*.5;order=(l-m)*(a+b)*.5
        diff=gain-loss
        assert np.array_equal(gate+order,diff)
        delta.append(dict(panel=k,g=g,noise=noise,a=u,b=v,n=len(w),wins=int(sum(diff>0)),losses=int(sum(diff<0)),
                     alert_component=100*w@gate,list_component=100*w@order,net=100*w@diff,
                     raw_list_delta=100*w@(l-m),alarm_delta=100*w@(a-b)))
        if ids is not None:
            for j in np.flatnonzero(diff):
                rows.append(dict(g=g,row=ids[j],noise=noise,a=u,b=v,alert_a=int(a[j]),present_a=int(l[j]),
                    alert_b=int(b[j]),present_b=int(m[j]),alert_term=gate[j],list_term=order[j],net=diff[j]))
def run_checks():
    validate(obj('census/receipt.json')['outputs'])
    validate(obj('risk/receipt.json')['outputs'])
    validate(obj('checks/contrast.json')['outputs'])
    proof=obj('evaluation/receipt.json')
    assert sha('evaluation/cases.csv')==proof['outputs']['cases']
    G=[];counter=[];within=[]
    approved={'M3','Role3','R3_11','R3_29','R3_47','A0','P10'}
    by=defaultdict(lambda:defaultdict(dict))
    for path in ('evaluation/cases.csv',pin_b('eval/cases.csv')):
        for r in read(path):
            if r['pool']!='dev' or r['scope']!='primary':continue
            key=r['method']+('_'+r['seed'] if r['seed']!='0' else '')
            if key not in approved:continue
            a,l=int(r['alarm']),int(r['raw_top'])
            assert a*l==int(r['top_hit'])
            by[r['g'],r['noise']][key][int(r['row'])]=(a,l)
    assert len(by)==60
    for (g,n),r in by.items():
        assert set(r)==approved
        ids=sorted(r['A0'])
        assert len(ids)==12 and all(sorted(x)==ids for x in r.values())
        data={k:np.array([q[i] for i in ids],float).T for k,q in r.items()}
        compare(G,counter,'sample',g,n,data,np.full(12,1/12.),ids)
    cuts={(q['noise'],q['eval_fold'],q['method']+('_'+q['seed'] if q['seed']!='0' else '')):float(q['threshold'])
          for q in read(P/'thresholds.csv') if q['pool']=='dev'}
    for g,t in split.items():
        if t['role']!='dev':continue
        info=obj('census/'+g+'.json')
        meta=obj('risk/h'+t['fold']+'.json')
        raw='census/'+g+'.npy';p='risk/'+g+'.npy'
        assert sha(raw)==info['predictions'] and sha(p)==meta['outputs'][p] and meta['labels']==info['methods']
        fresh=np.load(raw,allow_pickle=False);healthy=np.load(p,allow_pickle=False)
        with np.load(pin_a('registry/'+g+'.npz'),allow_pickle=False) as src:cats=src['member_role']
        _,r,cnt=np.unique(cats,return_inverse=True,return_counts=True)
        assert len(cnt)==3
        w=np.tile(1./(6*cnt[r]),2);m=len(r)
        for j,n in enumerate(['main','fixed']):
            data={}
            for k,name in enumerate(info['methods']):
                v=fresh[j,:,:,k].reshape(2*m,7)
                a=(v[:,0]>cuts[n,t['fold'],name])&(v[:,1]>0)
                l=np.any(v[:,2:5]==np.tile(np.arange(m),2)[:,None],axis=1)
                data[name]=np.array([a,l],float)
                tail=-np.sort(-healthy[j,:,k])[:39]
                assert len(tail)==39 and np.all(np.isfinite(tail))
                vals=v[:,0];part=tail[:38][::-1]
                lt=np.searchsorted(part,vals,'left')
                eq=np.searchsorted(part,vals,'right')-lt
                rawp=lt+.5*eq+.4*((vals>tail[38])+.5*(vals==tail[38]))
                rate=(w@(rawp*l*(v[:,1]>0)))/38.4
                assert rate>=0 and rate<1
                within.append(dict(g=g,noise=n,method=name,scale=t['scale'],within=rate))
            compare(G,counter,'all',g,n,data,w)
    df=pd.DataFrame(G)
    means=df[df.a.str.startswith('R3')].groupby(['panel','g','noise','b']).mean(numeric_only=True).reset_index()
    means['a']='R3_mean'
    df=pd.concat([df,means],ignore_index=True)
    totals=[]
    matrix=np.random.default_rng(20261222).integers(0,30,size=(2000,30))
    for (panel,n,u,v),d in df.groupby(['panel','noise','a','b']):
        assert len(d)==30 and d.g.nunique()==30
        x=d.sort_values('g')
        m0=d.mean(numeric_only=True)
        h=dict(panel=panel,noise=n,a=u,b=v,n=int(m0.n*30+.5),wins=d.wins.sum(),losses=d.losses.sum())
        for k in ['alert_component','list_component','net','raw_list_delta','alarm_delta']:
            a=x[k].to_numpy()
            h[k]=a.mean()
            if k in ('alert_component','list_component','net'):
                h[k+'_lo'],h[k+'_hi']=np.quantile(a[matrix].mean(1),[.025,.975])
        assert abs(h['net']-h['alert_component']-h['list_component'])<1e-9
        totals.append(h)
    full=[r for r in read('census/paired.csv') if r['metric']=='top_avg' and r['exposure']=='all']
    for x in totals:
        if x['panel']!='all':continue
        ref=next(r for r in full if (r['noise'],r['a'],r['b'])==(x['noise'],x['a'],x['b']))
        assert max(abs(float(ref[k])-x[q]) for k,q in [('mean','net'),('lo','net_lo'),('hi','net_hi')])<1.e-8
    fold={(r['noise'],r['method']):float(r['partial_joint']) for r in read('risk/summary.csv') if r['exposure']=='all'}
    joint=[]
    for (n,k),s in pd.DataFrame(within).groupby(['noise','method']):
        assert len(s)==30
        joint.append(dict(noise=n,method=k,graphs=30,fold_pooled=fold[n,k],within_graph=s.within.mean(),
                     by_scale_min=s.groupby('scale').within.mean().min(),by_scale_max=s.groupby('scale').within.mean().max()))
    table(P/'attribution.csv',totals);table(P/'attribution_graph.csv',G);table(P/'switches.csv',counter)
    table(P/'within_graph.csv',within);table(P/'within.csv',joint)
    rec=dict(rows=len(totals),details=len(G),switched=len(counter),joint=len(joint),same_references=len(totals)//2,
        inputs=code('archive.py decomposition.py attribution_plan.md checks/contrast.json census/receipt.json risk/receipt.json evaluation/receipt.json'),
        outputs=code('checks/attribution.csv checks/attribution_graph.csv checks/switches.csv checks/within_graph.csv checks/within.csv'))
    dump(P/'attribution.json',rec)
    return rec
