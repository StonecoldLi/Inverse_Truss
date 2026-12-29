"""Complex narrow-band response of hidden accelerometers. Measured truss only.
The hidden channels never inform trigger time, bin, fit or template choice on a test strike.
This is conditional response completion, not prediction of a full impact trace or an FRF.
"""
from common import *
from modal import library,state
from itertools import combinations
from collections import defaultdict
def extract_visible(y,vis):
    a=y[vis]
    power=(a.reshape(len(vis),-1,32)**2).mean((0,2))
    at=power.argmax()/16
    n=1024;i0=round((at+.08)*512);nfft=16384
    f=np.fft.rfftfreq(nfft,1/512)
    ii=np.flatnonzero((f>=35)&(f<=48))
    x=a[:,i0:i0+n];assert x.shape==(len(vis),n)
    z=np.fft.rfft((x-x.mean(axis=1,keepdims=True))*np.hanning(n),n=nfft)[:,ii]
    p=(abs(z)**2).sum(0);r=p.argmax();i=ii[r]
    delta=0.
    if 0<r<len(p)-1:
        a,b,c=np.log(p[r-1:r+2]);delta=.5*(a-c)/(a-2*b+c)
    # Now sample the hidden values at the *already fixed* bin for evaluation only.
    x=y[:,i0:i0+n]
    data=(x-x.mean(1,keepdims=True))@(np.hanning(n)*np.exp(-2j*np.pi*i*np.arange(n)/nfft))
    assert np.allclose(z[:,r],data[vis])
    return at,f[i]+delta*512/nfft,i,data
def unit(x):
    a=x*np.exp(-1j*np.angle(x.sum()))
    return a/np.linalg.norm(a)
def score(y,vis,test,shapes):
    x=shapes[:,vis]
    scale=(x.conj()@y[vis])/(np.abs(x)**2).sum(1)
    e=scale[:,None]*shapes-y[None,:]
    return tuple(np.linalg.norm(e[:,ix],axis=1)/np.linalg.norm(y[ix])for ix in [vis,test])
def run():
    lib=library();keys=sorted(lib);freq=np.array([lib[k][0] for k in keys])
    template=np.stack([lib[k][1] for k in keys]);assert keys[0]==(0,0,0)
    meta=read(R/'impact_diagnostics.csv');A=np.load(W/'raw.npy',mmap_mode='r')
    data={(int(m['group']),int(m['condition']),int(m['rep'])):x[:5] for m,x in zip(meta,A)}
    local=defaultdict(list);fk=defaultdict(list)
    for (g,c,r),y in data.items():
        if c==1:
            t,f,i,x=extract_visible(y,np.arange(5))
            local[g].append(unit(x));fk[g].append(f)
    m={g:np.mean(v,axis=0)for g,v in local.items()}
    lob={g:np.mean([v for k,v in m.items()if k!=g],axis=0)for g in m}
    # One read per masked observation. The nominal FE ratio is anchored to measured healthy shape.
    detail=[];rows=[]
    for n in range(1,5):
        for idx in combinations(range(5),n):
            vis=np.array(idx);invis=np.setdiff1d(np.arange(5),vis)
            mask=''.join(str(t+1)for t in idx)
            for (g,c,r),raw in data.items():
                if c==1: continue
                t,f,i,y=extract_visible(raw,vis)
                known=tuple(state[g][c-1])
                for inv in ([0,1] if mask=='234' else [0]):
                    phi=template[:,::-1] if inv else template
                    X=np.vstack([phi[0],lob[g],local[g][0],m[g],m[g]*phi/phi[0]])
                    ein,eout=score(y,vis,invis,X)
                    pose=int(np.argmin(ein[4:])) if n>1 else 0
                    df=np.abs(freq/freq[0]-f/np.median(fk[g]))
                    fpos=int(np.argmin(df))
                    row=dict(group=g,c=c,rep=r,visible=mask,n=n,reverse=inv,exact=int(min(known)>=0),time=t,Hz=f,bin=i,
                        FE=eout[0],LO_group=eout[1],first=eout[2],meanH=eout[3],inferred=eout[4+pose] if n>1 else np.nan,by_f=eout[4+fpos],
                        given_label=eout[4+keys.index(known)] if min(known)>=0 else np.nan,
                        freq_match=fpos,shape_match=pose if n>1 else -1)
                    detail.append(row)
                    if mask=='234' and not inv:
                        alt=raw.copy();alt[invis]=0.
                        at,af,ai,az=extract_visible(alt,vis)
                        assert (at,af,ai)==(t,f,i) and np.allclose(az[vis],y[vis])
    save('masked_hits.csv',detail)
    models=['FE','LO_group','first','meanH','inferred','by_f','given_label']
    tables=defaultdict(list)
    for row in detail:tables[tuple(row[k]for k in ['visible','reverse','group','c'])].append(row)
    for (mask,inv,g,c),hits in tables.items():
        d=np.array(state[g][c-1]);n=len(mask)
        stats=dict(visible=mask,n=n,reverse=inv,group=g,c=c,exact=int(min(d)>=0),count=len(hits))
        for method in models:
            vals=np.array([q[method]for q in hits])
            stats[method]=np.median(vals)
        # Group predictions by median visible error over repeated hits, on identical candidates.
        if mask=='234':
            visible=np.array([1,2,3]);test=np.array([0,4]);cost=[]
            phi=template[:,::-1]if inv else template
            for q in hits:
                _,_,_,y=extract_visible(data[g,c,q['rep']],visible)
                cost.append(score(y,visible,test,m[g]*phi/phi[0])[0])
            index=np.argmin(np.median(cost,axis=0));yp=np.array(keys[index])
            stats.update(shape_vote='|'.join(map(str,yp)),label='|'.join(map(str,d)),location=int(np.array_equal(yp>0,d!=0)),
                         mechanism=int(np.array_equal(np.where(yp>0,1+(yp>3).astype(int),0),np.where(d<0,-d,np.where(d>0,1+(d>3).astype(int),0)))))
        else: stats.update(shape_vote='',label='',location='',mechanism='')
        rows.append(stats)
    save('masked_conditions.csv',rows)
    summary=[]
    for inv in [0,1]:
        for mask in (['234'] if inv else ['234','1seen','2seen','3seen','4seen']):
            for exact in [0,1]:
                sets=[a for a in rows if a['reverse']==inv and (a['exact'] or not exact) and (a['visible']==mask if mask=='234' else a['n']==int(mask[0]))]
                for model in models:
                    w=np.array([v[model] for v in sets])
                    if not np.isfinite(w).all():continue
                    k=np.array([v['meanH']for v in sets])
                    res=dict(visible=mask,reverse=inv,exact_only=exact,method=model,N=len(w),med=np.median(w),mean=w.mean(),p90=np.percentile(w,90),betterH=(w<k-1e-10).sum(),worseH=(w>k+1e-10).sum())
                    if mask=='234':print(mask,inv,exact,model,len(w),np.round([res[t] for t in ['med','mean','p90']],4),res['betterH'])
                    summary.append(res)
    save('masked_summary.csv',summary)
    for inv in [0,1]:
        a=[x for x in rows if x['visible']=='234' and x['reverse']==inv]
        print('match',inv,sum(q['location'] for q in a),sum(q['mechanism']for q in a))
if __name__=='__main__':run()

