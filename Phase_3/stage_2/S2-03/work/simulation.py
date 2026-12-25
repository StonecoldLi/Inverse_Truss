"""Separate score distributions per distinct channel set, precision and nominal fingerprint."""
def limits(k,n):
    z=1.959963984540054
    p=k/n
    mid=p+z*z/(2*n)
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return dict(rate_fp=p,se=math.sqrt(p*(1-p)/n),lo=(mid-radius)/(1+z*z/n),hi=(mid+radius)/(1+z*z/n))
def main():
    if mode=='extend':
        for i in G:pin(ticket('main',i))
    x=registry(g)
    G0,N,mu,sd,layouts,stats=get_design(g)
    specs=bundle(g,x,G0,N,mu,sd,layouts)
    old=[]
    if mode=='main':
        for k in ('cuts.csv','null_check.csv'):
            old.append(next(r for r in rows(src(O,k)) if int(r['g'])==g and
                     (r['noise'],r['projection'],r['line'])==('main','raw','mc')))
    entries=[]
    for r in specs:
        if (r['rate']==10 and r['noise']=='main')!=(mode=='main') or r['ref']!=r['cfg']:continue
        budget()
        t0=time.perf_counter()
        spec,noise=make_spec(g,x,G0,N,mu,r)
        m=engine.model(spec,noise)
        prep=time.perf_counter()-t0
        del spec
        ref=r['cfg']
        for stream in (1,2):
            geo=r['arm']=='geo'
            t1=time.perf_counter()
            if geo:
                v=old[stream-1]
                assert v['model_id']==m['model_id'] and v['version']==mc.VERSION
                a=arrays(src(O,v['evidence']))
                data={k:a[k] for k in ('score','improved','first_n','n')}
            else:data=mc.draw(m,stream)
            sec=time.perf_counter()-t1
            if stream==1:cuts=mc.table(m,data['score'])
            alarm,refusal,num=mc.decide(data,cuts,'mc')
            k=int(alarm.sum())
            if geo:assert k==int(v['alarms']) and float(v['cut'])==cuts['mc']
            n=len(alarm)
            assert n==(9999 if stream==1 else 10000)
            assert np.array_equal(alarm&(data['first_n']>3),refusal)
            file_name=ref+('_cal.npz' if stream==1 else '_val.npz')
            archive(file_name,**data,alarm=alarm,refusal=refusal)
            eq=int((data['score']==cuts['mc']).sum())
            entries.append(dict(g=g,ref=ref,stream=stream,noise_profile=m['noise'],version=mc.VERSION,
                model_id=m['model_id'],seed='|'.join(map(str,mc.seed(m,stream))),q=m['q'],members=m['m'],
                n=n,rank=9500,cut=cuts['mc'],equals=eq,above=int((data['score']>cuts['mc']).sum()),
                alarms=k,refusals=int(refusal.sum()),failures=0,**limits(k,n),prepare_s=prep if stream==1 else 0,
                simulate_s=sec,source='01/main/raw/mc' if geo else '03',
                path=(out/file_name).relative_to(W).as_posix(),sha256=writes[key(out/file_name)]))
        del m
    assert len({r['seed'] for r in entries})==len(entries)
    assert len(entries)>0
    table('scores.csv',entries)
