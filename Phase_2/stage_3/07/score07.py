"""Evaluate locked predictions, once. No training, selection, or prediction calls."""
from common07 import *
import score03 as m
def getrow(cols,j):
    return {k:('' if isinstance(z[j],(np.floating,float)) and not np.isfinite(z[j]) else z[j]) for k,z in cols.items()}
def extra(x,ids,F,Y,P):
    crit=np.argsort(-abs(Y[1]),axis=1,kind='stable')[:,:int(np.ceil(.05*Y[1].shape[1]))]
    a=m.channels(Y,P)
    f,signed=m.fields(x,ids,F,Y,P,crit)
    a.update(f)
    fe,pr=[np.take_along_axis(z,crit,axis=1) for z in (Y[1],P[1])]
    a.update(critical_flip=(fe*pr<0).sum(1),critical_n=np.full(len(F),crit.shape[1]))
    for k in ('hit2','hit99','joint'):a['all_'+k]=np.prod([a[q+'_'+k] for q in Q],axis=0)
    z=[]
    for vv in (Y,P):
        u=np.zeros_like(F);u[:,x['free']]=vv[0]
        z.append(u[:,2::3])
    for j,key in enumerate(['FE','pred']):
        u=abs(z[j]);peak=u.max(1)
        ties=u>=peak[:,None]-np.maximum(1e-12,peak*1e-8)[:,None]
        a[key+'_ties']=ties.sum(1)
        uid=ids['node_ids'].astype('int64')
        which=np.where(ties,uid[None,:],np.iinfo(np.int64).max).argmin(1)
        if j==0:i=which;mask=ties
        else:k=which
        a[key+'_tie_id']=uid[which]
    a['peak_gap']=abs(z[1]).max(1)-abs(z[0]).max(1)
    a['same_signed']=(z[1]-z[0])[np.arange(len(i)),i]
    a['peak_hit']=mask[np.arange(len(k)),k].astype(int)
    a['strict_hit']=(a['FE_z_id']==a['pred_z_id']).astype(int)
    a['dist_m']=norm(x['xyz_m'][i]-x['xyz_m'][k],axis=1)
    for j,q in enumerate(Q):
        v=m.metric(q,Y[j][0],P[j][0])
        assert abs(v['e']-a[q][0])<1e-11 and v['joint']==a[q+'_joint'][0]
    return a,crit,signed
def envelope(Y,P):
    for sign,key in [(1,'tension'),(-1,'compression')]:
        y=sign*Y[:30];p=sign*P[:30]
        truth=y.max(0);best=p.max(0);active=truth>0
        ties=y>=truth-np.maximum(1e-6,1e-8*abs(truth))
        ctrl=p.argmax(0)
        hit=ties[ctrl,np.arange(len(ctrl))]&(best>0)&active
        arr=np.column_stack((sign*truth,sign*best,y.argmax(0)+1,ctrl+1,active,hit,ties.sum(0)))
        yield key,arr,dict(eligible=active.sum(),control_hits=hit.sum(),ties=(active&(ties.sum(0)>1)).sum(),
                 MAE=abs(best[active]-truth[active]).mean() if active.any() else '',bars=len(active))
def side(keys,spec,Y,P,d):
    ii={k:i for i,k in enumerate(keys)}
    for j,key in enumerate(keys):
        s=spec[key]
        if s['kind'] not in ('W','coeff'):continue
        w=ii[s['wind']]
        if s['kind']=='coeff':
            y=[v[j:j+1] for v in P];p=[v[:1]+float(s['coef'])*v[w:w+1] for v in P]
            typ='self'
        else:
            y=[(v[j]-v[w])[None,:] for v in Y];p=[(v[j]-v[w])[None,:] for v in P]
            typ='increment'
        entries=getrow(m.channels(y,p),0)
        yield dict(key=key,group=s['group'],wind=s['wind'],diagnostic=typ,**entries)
def graph(D,r,checks,flist):
    t=r['tag'];catalog=spec(D.name)
    z=inputs(D,r);F=z.pop('F')
    dest=D/'references'/(t+'.npz');idpath=D/'ids'/(t+'.npz')
    assert sha(dest)==checks[t] and sha(idpath)==r['ids_sha']
    ids=load(idpath);y=load(dest);Y=[y[q] for q in Q];keys=r['keys'].split()
    head={k:r[k] for k in ('tag','family','scale','role','grid_class','bars')}
    sides=[];env=[];data=[];store={};cache={}
    for w in read(R/'models.csv'):
        fid=w['id'];h=dict(**head,**{k:w[k] for k in ['arm','seed','mode','step']})
        if fid not in cache:
            f=D/'predictions'/t/(fid+'.npz');assert sha(f)==flist[t,fid]
            z0=load(f);P=[z0[q] for q in Q]
            a,crit,signed=extra(z,ids,F,Y,P)
            store['critical_ids']=ids['member_ids'][crit];store[fid+'_error']=signed
            e=[];s=[]
            if r['role']=='main':
                for k,arr,summary in envelope(Y[1],P[1]):
                    store[fid+'_'+k]=arr;e.append(dict(sign=k,**summary))
                s=list(side(keys,catalog,Y,P,D.name))
            cache[fid]=a,e,s
        a,e,s=cache[fid]
        sides.extend(dict(h,**v) for v in s);env.extend(dict(h,**v) for v in e)
        for j,k in enumerate(keys):
            c=catalog[k]
            data.append(dict(h,key=k,group=c['group'],kind=c['kind'],side=c['side'],valid=1,**getrow(a,j)))
    pack(D/'fields'/(t+'.npz'),**store)
    return data,env,sides
def run(d):
    D=stage(d)
    assert not (D/'scored.json').exists()
    stamp=js(D/'ref_pass.json');lock=js(D/'locked.json')
    assert sha(D/'locked.json')==stamp['locked'] and sha(D/'stability.csv')==stamp['stability']
    assert lock['failures']==0 and lock['models']==sha(R/'models.csv')
    checks={r['tag']:r['y_sha'] for r in read(D/'stability.csv')}
    fs={(z['tag'],z['id']):z['sha'] for z in read(D/'prediction_files.csv')}
    # Every comparison in one pass. Chunks are immutable for restart after an interrupted write.
    names=['scores','seen_X','wind_aux','envelopes','wind_diagnostics']
    targets={k:D/(k+'.csv') for k in names}
    totals=Counter()
    for i,r in enumerate(book(d)):
        base=D/'chunks'/r['tag']
        if not (base/'done.json').exists():
            rows,es,ss=graph(D,r,checks,fs)
            sets=dict(scores=[a for a in rows if a['group']!='aux'],wind_aux=[a for a in rows if a['group']=='aux'],
                 envelopes=es,wind_diagnostics=ss) if r['role']=='main' else {'seen_X':rows}
            for k,v in sets.items():table(base/(k+'.csv'),v)
            dump(base/'done.json',{k:len(v) for k,v in sets.items()})
        totals.update(js(base/'done.json'))
        if i%5==0:print(d,i,r['tag'],flush=True)
    for k,n in totals.items():
        dest=targets[k];tmp=dest.with_suffix('.tmp');num=0;header=None
        with tmp.open('wb') as out:
            for r in book(d):
                f=D/'chunks'/r['tag']/(k+'.csv')
                if not f.exists():continue
                with f.open('rb') as src:
                    h=src.readline()
                    if header is None:header=h;out.write(h)
                    assert h==header
                    raw=src.read();num+=raw.count(b'\n');out.write(raw)
        assert num==n
        if dest.exists():assert sha(dest)==sha(tmp);tmp.unlink()
        else:tmp.rename(dest)
    assert [totals[k] for k in names[:3]]==[lock['counts'][k]*54 for k in ['main','seen','aux']]
    dump(D/'scored.json',dict(completed=time.time(),totals=totals,files={k:sha(targets[k]) for k in totals}))
if __name__=='__main__':run(sys.argv[1])
