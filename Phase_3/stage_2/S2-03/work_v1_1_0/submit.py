"""Trusted one-case adapter. Existing immutable predictions are addressed, never fed back."""
def repeats(g,q,eta):
    e=np.empty((40,3,q,2))
    e[:,0]=eta
    h=[]
    for j in range(40):
        for rep in (2,3):
            seed=[2026122603,g,j,rep]
            a=np.random.Generator(np.random.PCG64(seed)).standard_normal((2,q,2))
            e[j,rep-1]=a[1]-a[0]
            h.append(dict(g=g,j=j,rep=rep,seed='|'.join(map(str,seed)),frame_sha=digest(a),eta_sha=digest(e[j,rep-1])))
    assert len(set(r['frame_sha'] for r in h))==80
    table('repeats.csv',h)
    return e
def run_estimator(w):
    prior=module('prior_pipe',base('predict.py'))
    for name in ['np','json','hashlib','struct']:setattr(prior,name,globals()[name])
    start=time.perf_counter()
    x,G0,N,mu,sd,lays=nominal()
    specs=extract(frozen_layout(g))
    lines={v['cfg']:v for stage in ('cal10','calx') for v in rows(get(stage,g,'lines.csv')) if v['stream']=='1'}
    assert set(lines)==expected()
    obs=arrays(base(f'artifacts/generate/g{g}/frames.npz'))
    e=repeats(g,len(sd),obs['eta'])
    once=time.perf_counter()-start
    prepare=[]; timings=[]; tests=[]; pending=[]; estimates=[]; keys={}
    for r in specs:
        budget()
        name=r['cfg']
        v=lines[name]
        ref=v['ref']
        assert r['signature']==v['signature']
        ix=r['slots']
        m=r['rep']
        sig=obs['signal'][:,ix,None,:]
        delta=sig+e[:,:m,ix,:].transpose(0,2,1,3)*r['sigma'][None,:,None,:]
        data=np.ascontiguousarray(delta).reshape(40,-1)
        assert data.shape==(40,int(v['q'])) and np.isfinite(data).all()
        fresh=v['alias']=='0'
        if fresh:
            assert v['source']=='1.1.0' and ref==name
            t=time.perf_counter()
            sp=bindings(g,x,G0,N,mu,r)
            seconds=prior.arm_model(w,v,sp,'declared',archive_line(v)['score'])
            prepare.append(dict(g=g,cfg=name,load_once_s=once if not prepare else 0,worker_s=seconds,prepare_s=time.perf_counter()-t))
            del sp
            order=[0,1,38,39]
            first={j:prior.send(w,data[j])[0] for j in order}
            last={j:prior.send(w,data[j])[0] for j in reversed(order)}
            assert first==last
            tests.append(dict(g=g,cfg=name,replay_equal=1,extra_calls=8,blocked_open=1,sha256=hashlib.sha256(json.dumps(first,sort_keys=True).encode()).hexdigest()))
        for j,u in enumerate(data):
            h=digest(u)
            pending.append(dict(cfg=name,rate=r['rate'],arm=r['arm'],noise=r['noise'],g=g,j=j,ref=ref,
                           source=v['source'],alias=v['alias'],cut=v['cut'],input_sha=h,model_id=v['model_id']))
            if fresh:
                a,ms,sent=prior.send(w,u)
                assert sent==h
                if j in first:assert a==first[j]
                estimates.append(dict(cfg=name,rate=r['rate'],arm=r['arm'],noise=r['noise'],g=g,j=j,ref=name,input_sha=h,
                    cut=v['cut'],applicable=int(a['applicable']),score=a['score'],p_mc=a['p_mc'],improved=int(a['improved']),
                    alarm=int(a['alarm']),refusal=int(a['refusal']),over_budget=int(a['over_budget']),group_n=a['group_n'],
                    pre='|'.join(a['pre']),candidates='|'.join(a['candidates']),first=a['first'],estimate=a['estimate'],
                    interval=json.dumps(a['interval'],separators=(',',':')),failure=a['failure']))
                timings.append(dict(g=g,j=j,ref=name,ms=ms,rods=v['members'],q=v['q']))
                keys[name,j]=h
            elif v['source']=='1.1.0':assert keys[ref,j]==h
    assert len(pending)==840 and len(timings)==40*len(prepare)==len(estimates)
    for n,d in [('fresh',estimates),('bindings',pending),('online',timings),('prep',prepare),('probes',tests)]:table(n+'.csv',d)
def main():
    for i in G:pin(ticket('calx',i))
    worker=base('worker.py')
    base('engine.py')
    w=subprocess.Popen([sys.executable,'-I','-B',str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        run_estimator(w)
        w.stdin.write(b'E')
        w.stdin.flush()
        stat=json.loads(w.stdout.readline())
        assert w.wait(timeout=30)==0 and stat['real_open'] and stat['peak_mib']<3584 and stat['base']==mc.VERSION
        stat['allowed_imports']={key(p):inputs[key(p)] for p in (worker,B/'engine.py',O/'threshold.py')}
        dump('worker.json',stat)
    finally:
        if w.poll() is None:w.kill()
