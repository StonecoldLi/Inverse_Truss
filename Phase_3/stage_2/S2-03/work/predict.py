"""Trusted adapter. Thresholds precede observation use, all predictions precede scoring."""
def asbytes(a):return np.ascontiguousarray(a,dtype='<f8').tobytes()
def answer(p):
    p.stdin.flush()
    v=p.stdout.readline()
    if not v:raise RuntimeError('failed estimator')
    return json.loads(v)
def arm_model(p,r,sp,noise,cal):
    meta={k:v for k,v in sp.items() if not isinstance(v,np.ndarray)}
    msg=json.dumps(dict(**meta,noise=noise),separators=(',',':')).encode()
    p.stdin.write(b'M'+struct.pack('<I',len(msg))+msg)
    for k in ('rho','directions','cov','T'):
        p.stdin.write(memoryview(np.ascontiguousarray(sp[k],dtype='<f8')).cast('B'))
    p.stdin.write(asbytes(cal))
    h,cut,sec,blocked=answer(p)
    assert blocked and h==r['model_id'] and cut==float(r['cut'])
    return sec
def send(p,v):
    payload=asbytes(v)
    p.stdin.write(b'D'+payload)
    out,ms,h=answer(p)
    assert hashlib.sha256(payload).hexdigest()==h
    return out,ms,h
def run(p):
    t=time.perf_counter()
    x=registry(g)
    G0,N,mu,sd,lays,stats=get_design(g)
    specs=bundle(g,x,G0,N,mu,sd,lays)
    cuts={r['ref']:(stage,r) for stage in ('main','extend') for r in rows(get(stage,g,'scores.csv')) if r['stream']=='1'}
    assert len(cuts)==stats['models']
    observed=arrays(get('generate',g,'frames.npz'))
    load=time.perf_counter()-t
    predictions=[]
    prep=[]
    checks=[]
    cache={}
    timings=[]
    for s in specs:
        budget()
        name=s['cfg']
        ref=s['ref']
        stage,r=cuts[ref]
        if name==ref:
            t=time.perf_counter()
            sp,noise=make_spec(g,x,G0,N,mu,s)
            path=get(stage,g,ref+'_cal.npz')
            assert inputs[key(path)]==r['sha256']
            seconds=arm_model(p,r,sp,noise,arrays(path)['score'])
            prep.append(dict(g=g,cfg=name,load_once_s=load if not prep else 0,worker_s=seconds,prepare_s=time.perf_counter()-t))
            del sp
            ix=s['slots']
            data=(observed['signal'][:,ix,:]+observed['eta'][:,ix,:]*s['sigma']).reshape(40,-1)
            assert data.shape==(40,int(r['q'])) and np.isfinite(data).all()
            # Fixed order checks, using the same actual worker and no target data.
            probes=[0,1,38,39]
            a={j:send(p,data[j])[0] for j in probes}
            b={j:send(p,data[j])[0] for j in probes[::-1]}
            assert a==b
            records=[]
            for j in range(40):
                v,ms,h=send(p,data[j])
                if j in a:assert a[j]==v
                records.append(dict(g=g,j=j,ref=ref,input_sha=h,cut=r['cut'],applicable=int(v['applicable']),
                    score=v['score'],p_mc=v['p_mc'],improved=int(v['improved']),alarm=int(v['alarm']),
                    refusal=int(v['refusal']),over_budget=int(v['over_budget']),group_n=v['group_n'],
                    pre='|'.join(v['pre']),candidates='|'.join(v['candidates']),first=v['first'],
                    estimate=v['estimate'],interval=json.dumps(v['interval'],separators=(',',':')),failure=v['failure']))
                timings.append(dict(g=g,j=j,ref=ref,ms=ms,rods=r['members'],q=r['q']))
            cache[ref]=records
            checks.append(dict(g=g,ref=ref,order_tests=len(a),equal=int(a==b),blocked=1,
                            probe_sha=hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()))
        for row in cache[ref]:
            predictions.append(dict(cfg=name,rate=s['rate'],arm=s['arm'],noise=s['noise'],**row))
    assert len(predictions)==40*len(specs)
    table('submitted.csv',predictions)
    table('online.csv',timings)
    table('prep.csv',prep)
    table('probes.csv',checks)
def main():
    for i in G:
        for stage in ('main','extend','generate'):pin(ticket(stage,i))
    worker=pin(W/'worker.py')
    p=subprocess.Popen([sys.executable,'-I','-B',str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        run(p)
        p.stdin.write(b'E')
        stat=answer(p)
        assert p.wait(timeout=30)==0 and stat['real_open'] and stat['peak_mib']<3584
        stat['allowed_imports']={key(k):inputs[key(k)] for k in (worker,W/'engine.py',O/'threshold.py')}
        dump('worker.json',stat)
    finally:
        if p.poll() is None:p.kill()
