"""Read-only checks for the release and the original work referenced by it."""
import sys,io,csv,hashlib,json
from pathlib import Path
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
W=Path(__file__).resolve().parent
O=W.parent/'work'
ROOT=W.parents[3]
def check(p,h,root):
    assert p.resolve()==p and p.is_relative_to(root)
    data=p.read_bytes()
    assert hashlib.sha256(data).hexdigest()==h,p
    return data
def read(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def verify_old():
    old=read(check(O/'manifest.csv','b5ea3cd44b9552c074e1aaab02936c8c10d696ec182cd5522267287756b0c5ad',O))
    assert len(old)==995
    for r in old:check(O/r['file'],r['sha256'],O)
    check(W.parent/'review/review.md','71b685a49d811d4f78f0c8e010fa985285becee5401adcbb8dbb2e22aa8e0221',W.parent/'review')
def internal():
    logs={}
    for n in ('pilot','trial','seal','compare','release','quality'):
        z=json.loads((W/'logs'/(n+'.json')).read_bytes())
        logs[n]=z
        assert z['success'] and all({p['user_api'] for p in z[k]}=={'blas','openmp'} and all(p['num_threads']==1 for p in z[k]) for k in ('before','after'))
        for k,h in z['inputs'].items():check(ROOT/k,h,ROOT)
        for k,h in z['outputs'].items():check(W/k,h,W)
        assert all(r['allowed']=='1' for r in read(check(W/'logs'/(n+'.csv'),z['access_sha256'],W)))
    seal=json.loads((W/'probe/fixed.json').read_bytes())
    assert len(seal['files'])==112 and logs['trial']['end']<seal['at']<logs['compare']['start']
    for k,h in seal['files'].items():check(W/k,h,W)
    diagnostic=read((W/'probe_cases.csv').read_bytes())
    assert len(diagnostic)==336
    cases={(r['g'],r['j']):r for r in diagnostic}
    assert len(cases)==336
    count=0
    for g in seal['graphs']:
        path=W/'probe'/('g'+str(g))
        state={str(j):(.05,1,1,None) for j in range(12)}
        for r in read((path/'traces.csv').read_bytes()):
            count+=1
            j=r['j']
            d,step,cost,norm=state[j]
            assert d==float(r['before']) and step==int(r['step']) and step<=5
            assert norm is None or norm==float(r['r_before'])
            normj=float(r['Jnorm'])
            delta=-float(r['slope'])/normj**2 if normj>1e-7 else 0.
            x=d+max(-.15,min(.15,delta))
            assert abs(x-float(r['bounded_proposal']))<1e-13
            scale=float(r['alpha'])
            assert scale in (0.,1.,.5,.25,.125,.0625)
            assert (scale>0)==(r['status']=='accepted')==(float(r['r_before'])>float(r['r_after']))
            assert abs(float(r['after'])-(d+scale*(max(0.,min(.8,x))-d)))<1e-13
            state[j]=(float(r['after']),step+1 if scale else 99,cost+int(r['trials']),float(r['r_after']))
        for j,(d,step,cost,norm) in state.items():
            r=cases[str(g),j]
            assert d==float(r['cap_hat']) and cost==int(r['cap_FE']) and cost<=26
            assert abs(d-float(r['d']))==float(r['cap_L1'])
    assert count==sum(json.loads((W/'probe_result.json').read_bytes())['status_steps'].values())
    assert len(read((W/'recovery.csv').read_bytes()))==17160
    assert len(read((W/'endpoint_changes.csv').read_bytes()))==601
    assert len(read((W/'counterexample_keys.csv').read_bytes()))==122
    assert json.loads((W/'probe_result.json').read_bytes())['decision'] is False
def verify():
    data=(W/'manifest.csv').read_bytes()
    files=read(data)
    assert len(files)==len({r['file'] for r in files})
    for r in files:assert len(check(W/r['file'],r['sha256'],W))==int(r['bytes'])
    verify_old();internal()
    print('Verified',len(files),'release files, 995 original files, six phases, 112 fixed diagnostic artifacts.')
    print('SHA-256',hashlib.sha256(data).hexdigest())
if __name__=='__main__':verify()
