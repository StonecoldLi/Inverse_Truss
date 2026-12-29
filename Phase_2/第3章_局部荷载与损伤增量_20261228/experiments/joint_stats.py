"""Read the fixed-candidate experiment and form paired timing summaries. No clock pooling."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,csv,json,math,statistics as st
import numpy as np
P=Path(__file__).resolve().parents[1];R=P/'results'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def save(p,r):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(r[0]));w.writeheader();w.writerows(r)
def stats(out,root,replace_all=False):
    prefix='columns' if replace_all else 'joint'
    b=root/(prefix+'_cases');collected=defaultdict(list);mstats=[]
    head=list(read(b/'models.csv'))
    assert not json.loads((b/'failures.json').read_text(encoding='utf8')) and len(head)==(510 if replace_all else 300)
    cond={};obs={}
    for z in head:cond[z['g'],z['arm'],z['seed']]=int(z['rank'])
    bystructure=[]
    for f in sorted((b/'scores').glob('*.csv')):
        packs=defaultdict(list)
        for r in read(f):
            key=r['arm'],r['seed']
            packs[key].append(r)
        assert len(packs)==(17 if replace_all else 10)
        ref=([r for r in read(root/'joint_cases/scores'/f.name) if r['arm']=='direct'] if replace_all else packs['direct','0']);before=[r['initial_um'] for r in ref];target=[r['actual_um'] for r in ref]
        for (arm,seed),rows in packs.items():
            g=rows[0]['g'];assert len(rows)==384 and [r['initial_um'] for r in rows]==before and [r['actual_um'] for r in rows]==target
            for name in ('all','pure','M','G','point','pair','patch','scattered'):
                group=[r for r in rows if name in ('all',r['mode'],r['kind'])]
                act=[r for r in group if int(r['active'])]
                def mx(k):return max(float(r[k]) for r in group)
                obj=dict(g=g,arm=arm,seed=seed,scope=name,n=len(group),rank=cond[g,arm,seed],
                  before01=sum(float(x['initial_error_um'])<=.01 for x in group),after01=sum(float(x['total_error_um'])<=.01 for x in group),
                  Y0max=mx('initial_error_um'),deltaMax=mx('delta_error_um'),Y1max=mx('total_error_um'),
                  active=len(act),pass_rel=sum(int(x['accept_rel']) for x in act),pass_abs=sum(int(x['accept_abs']) for x in group),
                  max_rel=max(float(x['rel']) for x in act),JacPeak=mx('Jac_abs_m'),JacLin=mx('Jac_lin_um'),
                  Jabs=sum(int(x['Jac_accept_abs']) for x in group),Jactive=sum(int(x['Jac_active']) for x in group),
                  Jpass=sum(int(x['Jac_pass']) for x in group),JweakPeak=mx('Jac_weak_max_m'))
                bystructure.append(obj);collected[arm,seed,name].append(obj)
    save(out/(prefix+'_models.csv'),bystructure)
    records=[]
    for (arm,seed,name),rows in collected.items():
        assert len(rows)==30 and len(set(z['g'] for z in rows))==30
        obj=dict(arm=arm,seed=seed,scope=name,models=len(rows),min_rank=min(x['rank'] for x in rows),max_rank=max(x['rank'] for x in rows))
        for k in ('n','before01','after01','active','pass_rel','pass_abs','Jabs','Jactive','Jpass'):obj[k]=sum(x[k] for x in rows)
        for k in ('Y0max','deltaMax','Y1max','max_rel','JacPeak','JacLin','JweakPeak'):obj[k]=max(x[k] for x in rows)
        obj['complete_all']=sum(x['pass_abs']==x['n'] and x['pass_rel']==x['active'] for x in rows)
        records.append(obj)
        if name=='all':print(arm,seed,obj['pass_abs'],obj['active'],obj['pass_rel'],obj['deltaMax'],obj['Jactive'],obj['Jpass'])
    save(out/(prefix+'.csv'),records)
def times(out,root):
    b=root/'time_joint'
    groups=defaultdict(list)
    for row in read(b/'raw.csv'):
        groups[row['g'],row['output'],row['scenario'],int(row['batch']),row['method']].append(float(row['ms']))
    assert len(groups)==2580 and all(len(x)>=7 for x in groups.values())
    med={k:st.median(v) for k,v in groups.items()}
    data=[];cols=defaultdict(list)
    for key,raw in groups.items():
        g,o,label,n,arm=key
        if arm!='R' or label=='joint':continue
        setup=[med[g,o,'joint',1,k] for k in 'RHI']
        R0,H0,C0=setup;r=med[key];h=med[g,o,label,n,'H']
        row=dict(g=g,output=o,scenario=label,batch=n,R0=R0,H0=H0,I0=C0,
                    R=r,H=h,ratio=r/h,first=(R0+r)/(H0+h),extra=H0-R0,
                    save=int(r>h),early=int(R0+r>H0+h),batches=max(1,math.ceil((H0-R0)/(r-h))) if r>h else '',
                    first32=int(R0+32*r>H0+32*h))
        data.append(row);cols[o,label,n].append(row)
    assert len(data)==1200
    save(out/'joint_time_models.csv',data)
    summary=[];rng=np.random.default_rng(67211);sample=rng.integers(0,30,(10000,30))
    for (o,label,n),rs in cols.items():
        assert len(rs)==30
        rs.sort(key=lambda row:row['g'])
        v=dict(output=o,scenario=label,batch=n,models=len(rs))
        for k in ['R0','H0','I0','R','H','ratio','first','extra','batches']:
            numbers=[r[k] for r in rs if r[k]!=''];v[k]=st.median(numbers) if numbers else ''
        for k in ['ratio','first']:
            z=np.median(np.array([r[k] for r in rs])[sample],axis=1)
            v[k+'_lo'],v[k+'_hi']=np.quantile(z,[.025,.975])
        for k in ['save','early','first32']:v[k]=sum(r[k] for r in rs)
        summary.append(v)
    save(out/'joint_time.csv',summary)
    print(len(data),'model rows')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path);cli.add_argument('--root',type=Path,default=R)
    cli.add_argument('--mode',choices=['accuracy','timing','both'],default='both')
    a=cli.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.mode!='timing':
        stats(a.out,a.root)
        if (a.root/'columns_cases').is_dir():stats(a.out,a.root,True)
    if a.mode!='accuracy':times(a.out,a.root)

