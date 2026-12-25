"""No prior predictions, case keys, observed performance or truth allowed in this phase."""
def call(p,msg):
    p.stdin.write(msg)
    p.stdin.flush()
    answer=p.stdout.readline()
    if not answer:raise RuntimeError("worker stopped")
    return json.loads(answer)
def prepare(p,g,m,s,roles,r):
    v={k:x for k,x in s.items() if isinstance(x,np.ndarray)}
    meta={k:x for k,x in s.items() if k not in v}
    b=io.BytesIO()
    tmp=readspec(g,m)['score']
    np.savez(b,spec=json.dumps(meta),roles=roles if m.startswith("Class") else np.array([],dtype="U1"),
             method=m,scores=tmp,**v)
    a=b.getvalue()
    fid,bid,cut,sec=call(p,b'M'+struct.pack("<I",len(a))+a)
    assert fid==r['model_id'] and bid==r['binding'] and cut==float(r['cut'])
    assert call(p,b'G')==dict(blocked=True)
def pack(x,y,m):
    if m=='nominal':return y
    if m=='paired':return y-x
    assert m=='joint'
    return np.hstack((x,y))
def runone(p,g,m,j,kind,x):
    content=bits(x)
    v,ms=call(p,b'D'+content)
    return dict(g=g,j=j,method=m,kind=kind,input_sha=hbytes(content),
                output_sha=hbytes(json.dumps(v,allow_nan=False,sort_keys=True).encode()),
                applicable=int(v['applicable']),alarm=int(v['alarm']),refusal=int(v['refusal']),failure=v['failure'],
                score=v['score'],p_mc=v['p_mc'],candidates="|".join(v['candidates']),first=v['first'],ms=ms)
def pair(obs,mu,tag):
    return obs['z0'+tag]-mu,obs['z1'+tag]-mu
def diagnostic(x,sd):
    t=(x/sd).reshape(len(x),-1,2)
    return np.square(t-t.mean(axis=1,keepdims=True)).sum(axis=(1,2))
def shift(p,sd):
    sign=np.zeros(p)
    sign[:p//2]=1
    sign[-(p//2):]=-1
    sign/=np.sqrt(np.mean(sign**2))
    b=sign[:,None]*np.array([2.,-2.])*sd[:2]
    assert np.max(abs(b.mean(axis=0)))<1e-10
    assert np.allclose(np.mean((b/sd[:2])**2,axis=0),4.)
    return b.ravel()
def main():
    cuts={(int(r['g']),r['method']):r for r in rows(source("cuts.csv"))}
    assert len(cuts)==180
    order=[]
    results=[]
    probes=[]
    aux=[]
    p=subprocess.Popen([sys.executable,'-I','-B',str(here/'worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        # Preflight every configuration. Input arrays only, no labels or old output.
        for g in groups:
            budget()
            sp,roles=specs(g)
            obs=archive(source(f'observations/g{g}.npz'))
            mu=sp['nominal']['directions'].sum(axis=1)
            seq=np.random.default_rng([2026122403,g,2]).permutation(174)[:8].tolist()
            for m in (*mix,*z):
                prepare(p,g,m,sp['mix' if m in mix else m],roles,cuts[g,m])
                for tag in ([''] if m in mix else ['','_bias']):
                    name='bias' if tag else 'clean'
                    mat=obs['mix_delta'] if m in mix else pack(*pair(obs,mu,tag),m)
                    def send(ids):return {j:runone(p,g,m,j,name,mat[j]) for j in ids}
                    forward=send(seq)
                    rev=send(seq[::-1])
                    for j,a in forward.items():
                        b=rev[j]
                        assert a['applicable'] and a['input_sha']==b['input_sha'] and a['output_sha']==b['output_sha']
                        order.append(dict(**a,reverse_sha=b['output_sha']))
            if g==35:
                est=(time.perf_counter()-start)*30*6
                assert est<560 and peak()<1200
                dump('pilot.json',dict(g=g,checks=len(order),projected_s=est,peak_MiB=peak()))
        assert len(order)==2160
        table("order.csv",order)
        dump("gate.json",dict(at=stamp(),ordered=len(order),calls=2*len(order),open_after_model=180,
                               hash_equal=True,preflight_pass=True))
        for g in groups:
            budget()
            sp,roles=specs(g)
            obs=archive(source(f'observations/g{g}.npz'))
            mu=sp['nominal']['directions'].sum(axis=1)
            sd=np.sqrt(sp['nominal']['cov'].diagonal())
            n=len(sd)//2
            assert np.array_equal(sd,np.tile(sd[:2],n))
            x,y=pair(obs,mu,'')
            u,v=pair(obs,mu,'_bias')
            b=shift(n,sd)
            xp,yp=x+b,y+b
            df=2*(n-1)
            cut=float(stats.chi2.ppf(.99,df))
            arrays=[diagnostic(a,sd) for a in (x,u,xp)]
            assert np.max(abs(arrays[0]-arrays[1]))<1e-8
            for j in range(174):
                aux.append(dict(g=g,j=j,p=n,df=df,cut=cut,clean=arrays[0][j],uniform=arrays[1][j],spatial=arrays[2][j]))
            for m in z:
                prepare(p,g,m,sp[m],roles,cuts[g,m])
                mat=pack(xp,yp,m)
                for j in range(174):
                    if m=='nominal':probes.append(runone(p,g,m,j,'z0_only',x[j]))
                    results.append(runone(p,g,m,j,'spatial',mat[j]))
        status=call(p,b'E')
        assert p.wait(timeout=20)==0 and status['open_start'] and status['open_end'] and status['peak_mib']<1536
        status.update(project_imports=[key(here/'worker.py'),key(base/'core.py'),key(threshold)],
                      real_open_target=key(here/'plan.md'),denied_as_expected=2+30*(6+3))
        dump('worker_status.json',status)
    finally:
        if p.poll() is None:p.kill()
    assert len(probes)==len(aux)==5220 and len(results)==15660
    table('baseline.csv',probes)
    table('spatial.csv',results)
    table('diagnostic.csv',aux)
    dump('submission.json',dict(at=stamp(),version=version,baseline=len(probes),spatial=len(results),
                                diagnostic=len(aux),hashes=dict(written),inputs=objhash()))
    print('submitted',len(probes),len(results),len(aux),len(order),flush=True)
