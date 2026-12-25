"""Exploratory fixed increment cap. No labels or scores. Skip the two review graphs."""
def files(g):
    return ['probe/g%d/%s'%(g,n) for n in ('submission.csv','traces.csv','worker.json','receipt.json')]
def confirm(g):
    names=files(g)
    z=json.loads(here(names[-1]))
    assert z['g']==g and set(z['files'])==set(names[:-1])
    for k,h in z['files'].items():assert H(here(k))==h
    for k,h in z['code'].items():assert H(here(k))==h
def run(g):
    names=files(g)
    if (W/names[-1]).exists():
        confirm(g)
        return
    t0=time.perf_counter()
    meta=json.loads(old(f'artifacts/known/g{g}/worker.json'))
    pins=meta['files']
    code={k:H(here(k)) for k in ['run.py','trial.py','worker.py','engine.py','plan.md']}
    for k,(s,h) in pins.items():
        if k in ('worker','engine'):
            n=k+'.py';pins[k]=[rel(W/n),code[n]]
        else:read(ROOT/s,h)
    x=npz(f'artifacts/known/g{g}/nominal.npz')
    data=npz(f'artifacts/known/g{g}/frames.npz')['delta_mm']
    assert data.shape==(12,len(x['pick']),2)
    family=('C1' if g<35 else 'C2' if g<45 else 'F1')
    ix=[]
    for role in ('upper_chord','lower_chord','web'):
        idx=np.flatnonzero(x['member_role']==role)
        norm2=np.sum((x['T'][idx]/(np.sqrt(2)*x['sigma']))**2,axis=(1,2))
        ix.extend([int(idx[np.argmax(norm2)])]*4)
    submissions=[];trace=[]
    with subprocess.Popen([sys.executable,'-I','-B',str(W/'worker.py')],text=True,encoding='utf8',
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as q:
        def send(d):
            q.stdin.write(json.dumps(d)+'\n');q.stdin.flush()
            return json.loads(q.stdout.readline())
        head=send(dict(pins=pins,known=True,diagnostic=True,family=family,model_id=meta['model_id']))
        assert not head['grad'] and head['cut']==meta['cut']
        def one(j):return send(dict(index=ix[j],obs=data[j].ravel().tolist()))
        def clean(result):
            return [{k:v for k,v in r.items() if not k.endswith('_ms')} for r in result[1]],result[2]
        for j in range(12):
            reply=one(j)
            if j==0:probe=clean(reply)
            pool,methods,steps=reply
            assert pool['pool_n']==1 and pool['pool']==str(x['member_ids'][ix[j]])
            assert [r['method'] for r in methods]==['closed','zero','B11-S1','B11-S3','B11-S5']
            r=methods[-1]
            assert not r['failed'] and r['fe']<=26 and r['jac']<=5 and len(steps)==r['jac']
            assert r['member_hat']==pool['pool'] and all(abs(a[7]-a[3])<=.150000000000001 for a in steps)
            submissions.append(dict(g=g,j=j,member_hat=r['member_hat'],d_hat=r['d_hat'],best_r=r['best_r'],
                fe=r['fe'],jac=r['jac'],batches=r['proxy_batches'],failed=r['failed'],diverged=r['diverged'],
                ms=r['online_ms']))
            for step in steps:
                a=dict(zip('branch candidate step before r_before Jnorm slope bounded_proposal clipped trials alpha after r_after status'.split(),step))
                a['gn_delta']=-a['slope']/a['Jnorm']**2 if a['Jnorm']>1e-7 else 0.
                a['limited']=int(abs(a['gn_delta'])>.15)
                trace.append(dict(g=g,j=j,**a))
        assert clean(one(0))==probe
        q.stdin.write('end\n');q.stdin.flush()
        session=json.loads(q.stdout.readline())
        assert q.wait(timeout=60)==0
    assert set(session['opens'])=={v[0] for v in pins.values()} and not session['reads_during_inference']
    assert peak()+session['peak_mib']<4096 and time.perf_counter()-t0<900
    table(names[0],submissions);table(names[1],trace)
    dump(names[2],dict(**session,**head,pins=pins,repeat=True))
    dump(names[3],dict(at=now(),g=g,seconds=time.perf_counter()-t0,code=code,files={k:outputs[k] for k in names[:-1]}))
    print(g,len(trace),round(time.perf_counter()-t0,2),session['peak_mib'],flush=True)
def main():
    if mode=='pilot':
        run(25);return
    previous('pilot');confirm(25)
    if mode=='trial':
        here('pilot.md')
        for i in G[1:]:run(i);budget()
    else:
        previous('trial')
        for i in G:confirm(i)
        dump('probe/fixed.json',dict(at=now(),graphs=G,n=336,files={k:H(here(k)) for i in G for k in files(i)}))
