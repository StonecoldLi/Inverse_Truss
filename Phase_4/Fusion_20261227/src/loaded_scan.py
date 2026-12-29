"""Two loads on one pre-bent member vs formation of a new bend.
Only a conditional injection in the vertical profile of the same 11 sighted strips.
"""
from equivalence import *
from windows import s0,X,S,samples,slices
def run():
    pts={t:dict(samples(t))for t in ['22','24']}
    ids={'all':np.arange(16),'uniform':np.array([0,5,10,15])}
    project={k:np.linalg.pinv(np.c_[X[ix],S[ix]])[2:]for k,ix in ids.items()}
    cuts={q['rule']:float(q['tau'])for q in read(R/'window_summary.csv')}
    rows=[];summary=[]
    for soft in [0,1]:
        z=model(soft);L=z['L']
        for m in [1,2]:
            PE=(m*np.pi)**2*EI/L**2
            for den in [1000,3000]:
                for d in [0.,.15]:
                    a=np.eye(2)[m-1,None,:]*L[:,None]/den
                    _,_,F=rod(L,a,np.full(len(L),d),z['N'],z['rho'],True)
                    q=F/((1-d)*PE[:,None])
                    assert np.min(1+q)>.88
                    actual=(L[:,None]/den)/(1+q)
                    for ix,edge in enumerate(z['edges']):
                        for sign in [-1,1]:
                            amp=actual[ix]*sign
                            def load(epoch,t):
                                v=pts[epoch][edge]
                                return slices(v,t*np.sin(m*np.pi*v[0]))
                            b=load('24',amp[1])
                            for mode,before in [('new',0.),('both',amp[0]),('repeat',amp[1])]:
                                y=b-load('22',before)
                                true=amp[1]-before
                                for k,idx in ids.items():
                                    obs=project[k]@y[idx]
                                    val=np.linalg.norm(obs);det=val>cuts[k]
                                    sign_ok=obs[m-1]*true>0 and np.argmax(abs(obs))==m-1
                                    # Ideal known axis with independent per-epoch coefficient noise.
                                    sd=abs(true)/(2*np.sqrt(2)*ndtri(.95))
                                    rows.append(dict(soft=soft,d=d,den=den,mode=m,sign=sign,edge=edge,diff=mode,layout=k,
                                        initial=L[ix]*sign/den,A=amp[0],B=amp[1],ideal_delta=true,single_sd_for5=sd,
                                        d1=obs[0],d2=obs[1],norm=val,cut=cuts[k],alarm=int(det),
                                        correct=int(det and sign_ok) if mode!='repeat'else ''))
        print('processed boundary',soft,flush=True)
    save('loaded_scan_trials.csv',rows)
    from collections import defaultdict
    groups=defaultdict(list)
    fields=['soft','d','den','diff','layout','mode']
    for v in rows:
        for n in [v['mode'],'all']:
            groups[tuple(v[k]for k in fields[:-1])+(n,)].append(v)
    for key,part in groups.items():
        rec=dict(zip(fields,key))
        delta=abs(np.array([x['ideal_delta']for x in part]))
        val=abs(np.array([x['initial']for x in part]))
        sd=np.array([x['single_sd_for5']for x in part])
        rec.update(n=len(part),alarm=sum(x['alarm']for x in part),
            sign_and_mode=sum(x['correct']for x in part)if rec['diff']!='repeat'else '',
            min_signal=delta.min(),median_signal=np.median(delta),max_signal=delta.max(),
            median_fraction=np.median(delta/val),peak_fraction=max(delta/val),
            median_required_sd=np.median(sd),max_required_sd=sd.max(),cut=part[0]['cut'])
        if rec['layout']=='all'and rec['den']==1000 and not rec['d']and rec['mode']=='all':
            print(*key,*(rec[k]for k in ['n','alarm','sign_and_mode','median_signal','max_signal','median_required_sd','cut']))
        summary.append(rec)
    save('loaded_scan_summary.csv',summary)
if __name__=='__main__':run()

