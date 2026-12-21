"""Check decisions against archived submissions, outcomes against labels, and summary tables."""
import io,json,zipfile
import numpy as np
import pandas as pd
from rebuild import ALL,EXTRA,POL,read_np,equal,require,channels,response,classify,savecsv

def data(path):
    names='graph points noise method row member role d rep scope trigger action kind alarm best top top_n first_n hit top_hit estimate error issued valid err05 err1e6 l1 refusal failed wrong candidate_fits score'.split()
    return pd.read_csv(path,encoding='utf-8-sig',usecols=names,dtype={k:str for k in ['member','top','best','kind']},float_precision='round_trip',low_memory=False)

def close(a,b,label):
    a=np.asarray(a)
    b=np.asarray(b)
    far=~np.isclose(a,b,rtol=0,atol=1.e-7,equal_nan=True)
    if np.any(far):raise ValueError((label,np.where(far)[0][:12]+1))
    return float(np.nanmax(abs(a-b))) if np.any(np.isfinite(a)) else 0.

def oldpick(archive,key,x,raw,initial,active,p,cut):
    # Strict maximum in 1.0 is sensitive to the last floating point bit.
    # Use archived initial proposals for that one historical choice only.
    def get(relative):return read_np(io.BytesIO(archive.read(relative+'.npz')))
    old=get('submitted/'+key+'_A')
    ix=np.flatnonzero(active)
    pts,fl=channels(len(x['pick']),p)
    sig=x['sigma'] if '_main_' in key else np.full(4,.01)
    mod=x['T'][:,pts,fl]/sig[fl]
    pr=x['T'][:,pts,fl]/(np.sqrt(2)*sig[fl])
    act=np.full(len(active),-1,dtype=int)
    for j in ix:
        ok=old['top'][j]>=0
        bar=old['top'][j,ok]
        rate=old['d'][j,ok]
        z=pr[bar]*np.expand_dims(rate/(1-rate*x['rho'][bar]),1)
        act[j]=np.argmax(z.max(axis=0)-z.min(axis=0))
    equal(act,get('requests/'+key)['action'][:,0],key+' original proposal')
    meas=get('visible/'+key+'_pick')
    template=(x['T'][:,:p,:2]/sig[:2]).reshape(len(x['rho']),-1)
    z=((raw['current']-raw['baseline'])/sig[:2]).reshape(len(active),-1)
    design=(.5*z@template.T,.5*(template**2).sum(axis=1),.5*(z**2).sum(axis=1))
    ids,updated=response(raw,mod,x['rho'],meas,act,pts,fl,x,design,z,template,'pick')
    new={k:v.copy() for k,v in initial.items()}
    for fld,v in updated.items():new[fld][ids]=v
    new['action']=act
    if key.endswith('cal'):cut=float(np.partition(new['score'],487)[487])
    classify(new,cut)
    return new,get('submitted/'+key+'_pick'),cut

def evaluate(a,fit,labels,model,records,key,method,p):
    n=len(a)
    equal(a.row.to_numpy(),np.arange(1,n+1),key+' rows')
    truth=labels['i']
    true=truth>=0
    rate=labels['d']
    reported=fit['alarm']&~fit['refuse']
    chosen=reported&(fit['group']==1)
    bar=fit['top'][:,0]
    hit=true&chosen&(truth==bar)
    covered=true&reported&np.any(fit['top']==truth[:,None],axis=1)
    amp=np.where(chosen,fit['d'][:,0],0.)
    require(np.isfinite(amp).all() and (amp>=0).all() and (amp<=.8000000000001).all(),'range')
    err=abs(amp-rate)
    action=fit['action']
    ids=model['member_ids']
    table=np.array(['new']*(2*(len(model['pick'])-p))+['load']*(p*2)+['repeat']*(p*2))
    scope=np.select([~true,rate<=.25],['healthy','primary'],default='strong')
    expected=dict(points=np.full(n,p),member=np.where(true,ids[truth],''),role=np.where(true,model['member_role'][truth],'healthy'),
             d=rate,rep=labels['rep'],scope=scope,trigger=fit['trigger'],action=action,
             kind=np.where(action>=0,table[action],''),alarm=fit['alarm'],best=np.where(chosen,ids[bar],''),
             top_n=reported*(fit['top']>=0).sum(1),first_n=fit['group'],hit=hit,top_hit=covered,issued=chosen,
             valid=hit,err05=hit&(err<=.05),err1e6=hit&(err<=1.e-6),refusal=fit['refuse'],wrong=chosen&~hit,
             candidate_fits=len(ids)*(1+(action>=0).astype(int)))
    top=np.full(n,'',dtype=object)
    for j in np.flatnonzero(reported):
        top[j]='|'.join(ids[fit['top'][j,fit['top'][j]>=0]])
    expected['top']=top
    for k,v in expected.items():
        arr=a[k].fillna('').to_numpy() if k in ('member','kind','best','top') else a[k].to_numpy()
        equal(arr,v,(key,method,k))
    diffs=[]
    for k,value in dict(score=fit['score'],estimate=np.where(chosen,amp,np.nan),error=np.where(hit,err,np.nan),l1=np.where(hit,err,rate+amp)).items():
        diffs.append(close(a[k].to_numpy(),value,(key,method,k)))
    for s in ('healthy','primary','strong'):
        use=scope==s
        records.append(dict(batch=key,method=method,scope=s,n=int(use.sum()),trigger=int(fit['trigger'][use].sum()),
               alarm=int(fit['alarm'][use].sum()),hit=int(hit[use].sum()),top_hit=int(covered[use].sum()),
               wrong=int(expected['wrong'][use].sum()),refused=int(fit['refuse'][use].sum()),disagreements=0))
    return max(diffs)

def summary(base,out,allrows):
    keys=['graph','noise','method']
    z=allrows.copy()
    k=['graph','noise','row']
    init=z.loc[z.method=='A',k+['top_hit','hit']].set_index(k)
    z=z.join(init,on=k,rsuffix='_A')
    z['top_net']=z.top_hit-z.top_hit_A
    z['hit_net']=z.hit-z.hit_A
    z['top_gain']=(z.top_net>0).astype(int)
    z['top_loss']=(z.top_net<0).astype(int)
    for col,value in [('new_point','new'),('new_load','load'),('repeated','repeat')]:z[col]=(z.kind==value).astype(int)
    count='alarm trigger hit top_hit issued valid err05 wrong refusal failed top_gain top_loss top_net hit_net new_point new_load repeated candidate_fits'.split()
    healthy=z[z.scope=='healthy']
    damaged=z[z.scope!='healthy']
    rows=[]
    for name,df,extra in [('health',healthy,[]),('sensitivity',damaged,['scope']),('triggered',z[z.trigger==1],['scope']),
                          ('by_rate',damaged,['scope','d']),('by_role',damaged,['scope','d','role'])]:
        by=keys+extra
        b=df.groupby(by)
        calc=b[count+['l1']].sum()
        calc['n']=b.size()
        calc['mae_on_hit']=b.error.mean()
        for fld in ['top','hit','valid']:calc[fld+'_rate']=calc['top_hit' if fld=='top' else fld]/calc.n
        reference=pd.read_csv(base/'feedback'/(name+'.csv'),float_precision='round_trip').set_index(by).sort_index()
        require(reference.index.equals(calc.index),name+' keys')
        if name=='sensitivity':
            h=healthy.groupby(keys).agg(health_n=('row','size'),fa=('alarm','sum'),health_trigger=('trigger','sum'))
            calc=calc.join(h)
        diffs=[]
        for col in calc:
            if col in ['l1','mae_on_hit','top_rate','hit_rate','valid_rate']:diffs.append(close(calc[col],reference[col],(name,col)))
            else:equal(calc[col].values,reference[col].values,(name,col))
        rows.append(dict(table=name,rows=len(calc),columns=len(calc.columns),max_abs_delta=max(diffs),disagreements=0))
    savecsv(out/'summary_checks.csv',rows)
    return sum(r['rows'] for r in rows)

def main(base,out,prior):
    original=data(base/'cases.csv')
    original=original[original.method.isin(ALL)&(original.noise!='none')]
    extra=data(base/'feedback/cases.csv.gz')
    both=pd.concat([original,extra],ignore_index=True)
    require(len(both)==346112,'rows')
    allcuts=json.loads((base/'submitted/calibration.json').read_bytes())
    allcuts.update(json.loads((base/'feedback/predictions/index.json').read_bytes())['thresholds'])
    checks=[];counts=[];cuts=[]
    with zipfile.ZipFile(base/'history/first.zip') as archive:
        with archive.open('cases.csv') as f:old=data(f)
        old=old[old.method=='pick'].copy()
        old['method']='v10_pick'
        groups=pd.concat([both,old],ignore_index=True).groupby(['graph','noise','method'])
        oldcuts=json.loads(archive.read('submitted/calibration.json'))
        for g,p in [('C2',8),('F1',12)]:
            x=read_np(base/'registry'/(g+'.npz'))
            for ns in ('main','fixed'):
                name=g+'_'+ns
                oldcut=None
                cut={}
                for split in ('cal','eval'):
                    key=name+'_'+split
                    raw=read_np(base/'visible'/(key+'.npz'))
                    ini=read_np(prior/(key+'_A.npz'))
                    labels=read_np(base/'private'/(key+'.npz'))
                    for m in ALL+('v10_pick',):
                        if m=='v10_pick':
                            fit,actual,oldcut=oldpick(archive,key,x,raw,ini,ini['trigger'],p,oldcut)
                            cutoff=oldcuts[name+'_pick']
                        else:
                            f=key+'_'+m+'.npz'
                            fit=read_np(prior/f)
                            actual=read_np(base/('feedback/predictions' if m in EXTRA else 'submitted')/f)
                            cutoff=allcuts[name+'_'+m]
                        n=len(fit['action'])
                        for field in ('alarm','refuse','group','top')+(() if m=='A' else ('action',)):
                            equal(fit[field],actual[field],(key,m,field))
                        equal(fit['trigger'],ini['trigger'],(key,m,'trigger'))
                        if m!='A':equal(fit['trigger'],fit['action']>=0,(key,m,'action frequency'))
                        diff={}
                        for fld in ('score','gap','d0','d','second_gap'):
                            if fld in actual:diff[fld]=close(fit[fld],actual[fld],(key,m,fld))
                        if split=='cal':
                            require((labels['i']==-1).all() and n==512,key+' calibration')
                            cut[m]=float(np.sort(fit['score'])[487])
                            require(cutoff==np.sort(actual['score'])[487],(key,m,'rank 488'))
                            delta=close(cut[m],cutoff,(key,m,'new threshold'))
                            cuts.append(dict(graph=g,noise=ns,method=m,cal_n=n,rank=488,observed=cutoff,recomputed=cut[m],abs_delta=delta))
                            row_error=0.
                        else:
                            require((labels['i']==-1).sum()==512,key+' checks')
                            a=groups.get_group((g,ns,m)).sort_values('row')
                            require(len(a)==n,(key,m))
                            row_error=evaluate(a,fit,labels,x,counts,key,m,p)
                        equal(fit['alarm'],(fit['score']>cut[m])&(fit['gap']>1.e-7+fit['d0']*1.e-10),(key,m,'decision'))
                        checks.append(dict(batch=key,method=m,n=n,trigger=int(fit['trigger'].sum()),alarm=int(fit['alarm'].sum()),
                                disagreements=0,max_score_delta=diff['score'],max_amplitude_delta=diff['d'],
                                max_numeric_delta=max(diff.values()),max_ledger_delta=row_error))
                print(name,flush=True)
    savecsv(out/'pointwise.csv',checks)
    savecsv(out/'recalibration.csv',cuts)
    savecsv(out/'decisions.csv',counts)
    total=summary(base,out,both)
    return dict(batches=len(checks),all_rows=sum(q['n'] for q in checks),calibrations=len(cuts),
                evaluation=len(both),additional_v10=len(old),supplement=len(extra),summary_cells=total,
                max_numeric_delta=max(q['max_numeric_delta'] for q in checks),
                max_amplitude_delta=max(q['max_amplitude_delta'] for q in checks),max_cut_delta=max(q['abs_delta'] for q in cuts))
