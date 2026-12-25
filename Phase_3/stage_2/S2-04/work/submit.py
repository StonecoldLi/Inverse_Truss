"""Evaluation-side stream, no scoring. Model outputs are archived before evaluation."""
def gate(x):
    m=mc.prepare(sources.spec(x,split[g]['family'],'main'),'main','raw')
    assert m['version']=='S2-01/A0/1.0.0'
    def find(n):
        r,=[r for r in rows(src(O,n)) if int(r['g'])==g and
            [r[k] for k in ('noise','projection','line')]==['main','raw','mc']]
        assert r['version']==m['version'] and r['model_id']==m['model_id'] and int(r['failed'])==0
        p=src(O,r['evidence']);assert sha(p)==r['sha256']
        return r,arrays(p)
    c,cal=find('cuts.csv')
    v,ver=find('null_check.csv')
    cuts=mc.table(m,cal['score'])
    assert int(c['B'])==9999 and int(c['rank1'])==9500 and cuts['mc']==float(c['cut'])==float(v['cut'])
    assert len(ver['score'])==int(v['n'])==10000 and v['stream']!=c['stream']
    assert mc.decide(ver,cuts,'mc')[0].sum()==int(v['alarms'])
    return m,cuts,cal['score'],dict(g=g,model_id=m['model_id'],version=m['version'],cut=cuts['mc'],
               calibration_sha=c['sha256'],verification_sha=v['sha256'],alarms=v['alarms'],n=v['n'])
def call(q):
    q.stdin.write(json.dumps(q.pending)+'\n')
    q.stdin.flush()
    return json.loads(q.stdout.readline())
def main():
    global sources,mc
    assert g in G
    known=mode=='known'
    if not known:
        for i in G:confirm('known',i)
    mech=module('mechanics',pin(W/'mechanics.py'))
    mc=module('threshold',src(O,'threshold.py'))
    sources=module('sources',src(O,'sources.py'))
    x=sources.read_registry(src(R,f'registry/{g}.npz'))
    direct=mech.Direct(x)
    m,c,cal,gate_row=gate(x)
    if known:
        sources.validate(x,split[g])
        archive('nominal.npz',**x,calibration=cal)
        table('gate.csv',[gate_row])
        nominal=out/'nominal.npz'
    else:
        nominal=get('known',g,'nominal.npz')
    base=ROOT/'Phase_2'
    pp=dict(nominal=pin(nominal),src=src(O,'sources.py'),mc=src(O,'threshold.py'),
        frozen=pin(S1/'T03-B/proxy/frozen.py','c19b87900d6ce4ba5ce2f28a56b18ec087c65de1b161682ccfa23d0d6f33ec37'),
        ops=pin(base/'stage_2/03/ops.py','e29efbf885ed2f3f05d42b5057af22f7747ecefa0576a3288ec0371dd29b31a7'),
        model=pin(base/'stage_3/03/model03.py','e34333d07bd9efcb38145401f56c052c561e82bfb39042c721ffc4e93f0a3e77'),
        w0=pin(base/'stage_2/03/runs/0aP_130_11/weights.npz','dd6b4e5048be798a01037f56dcaf2bb9b0f8e2560c38923a7f1b8ac255cc78b4'),
        w1=pin(base/'stage_3/03/runs/B11_11.npz','f2177bfb05e8345a5d53e680b7121648c834d6d2bcdf9292f79f96d0326394a9'),
        **{n:pin(W/(n+'.py')) for n in ('engine','proxies','worker')})
    packet=dict(pins={n:[key(p),inputs[key(p)]] for n,p in pp.items()},known=known,
                family=split[g]['family'],model_id=m['model_id'])
    with subprocess.Popen([sys.executable,'-I','-B',str(pp['worker'])],text=True,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding='utf8') as q:
        q.pending=packet
        head=call(q)
        assert head['cut']==c['mc'] and head['model_id']==m['model_id']
        grad=head.pop('grad')
        if known:
            indices=[]
            for r in grad:
                r['g']=g
                i,d,h=r['i'],r['d'],r['h']
                r['direct_fd_error_mm']=''
                if r['branch']=='physics':
                    if i not in indices:indices.append(i)
                    D=(direct.signal(((i,d+h),))-direct.signal(((i,d-h),)))/(2*h)
                    r['direct_fd_error_mm']=np.linalg.norm(D-x['T'][i]/(1-x['rho'][i]*d)**2)
                    r['passed']*=int(r['direct_fd_error_mm']<=r['limit_mm'])
            assert len(grad)==36 and len(indices)==3
            assert all(r['passed'] for r in grad),[r for r in grad if not r['passed']][:3]
            table('gradients.csv',grad)
            labels=[dict(j=j,row='',scope='known',member=m['ids'][i],d=d,member2='',d2='',
                     role=x['member_role'][i],min_kN=min(abs(direct.N[i]))/1000,noise_sha='')
                     for j,(i,d) in enumerate(itertools.product(indices,(.1,.25,.5,.8)))]
            obs=np.stack([direct.signal(((indices[j//4],r['d']),)) for j,r in enumerate(labels)])
        else:
            assert not grad
            truth=[r for r in rows(src(A,'truth.csv')) if int(r['g'])==g]
            obs,labels=mech.generate(g,direct,truth)
        archive('frames.npz',delta_mm=obs)
        table('labels.csv',labels)
        pool=[];sub=[];tr=[]
        def query(j):
            q.pending=dict(obs=obs[j].ravel().tolist())
            if known:q.pending['index']=indices[j//4]
            return call(q)
        def canonical(data):
            return [{k:v for k,v in r.items() if not k.endswith('_ms')} for r in [data[0]]+data[1]],data[2]
        for j in range(len(obs)):
            result=query(j)
            if j==0:probe=canonical(result)
            po,methods,steps=result
            assert len(methods)==11 and po['pool_n']<=10
            k=dict(group=mode,g=g,j=j)
            pool.append(dict(**k,**po))
            for v in methods:
                assert not v['failed'] and len(v['issued'].split('|'))<=3
                sub.append(dict(**k,**v))
            tr.extend([[mode,g,j]+s for s in steps])
            budget()
        assert probe==canonical(query(0))
        q.stdin.write('end\n');q.stdin.flush()
        cost=json.loads(q.stdout.readline())
        assert q.wait(timeout=60)==0 and cost['peak_mib']+peak()<4096
        assert set(cost['opens'])==set(k[0] for k in packet['pins'].values())
    dump('worker.json',dict(**head,**cost,files=packet['pins'],repeat_identical=True))
    table('pools.csv',pool)
    table('submission.csv',sub)
    buf=io.StringIO(newline='')
    wt=csv.writer(buf,lineterminator='\n')
    wt.writerow('group g j branch candidate step before r_before Jnorm slope raw clipped trials alpha after r_after status'.split())
    wt.writerows(tr)
    file('traces.csv',buf.getvalue().encode())
    dump('checks.json',dict(g=g,**direct.checks,observations=len(labels),traces=len(tr)))
