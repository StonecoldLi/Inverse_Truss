from run import *
from mechanics import *
import subprocess,io
def permute(x,o):
    rng=np.random.default_rng(211223)
    p=rng.permutation(98);r=rng.permutation(336);inv=np.argsort(p)
    def take(k,ix):return np.asarray(x[k])[ix].tolist()
    m=dict(x)
    for k in ['xyz_m','ball_mass_kg','other_mass_kg']:m[k]=take(k,p)
    for k in ['member_role','length_m','area_m2','density_kg_m3','E_Pa']:m[k]=take(k,r)
    m['connectivity']=inv[np.array(x['connectivity'])[r,::-1]].tolist()
    m['force_N']=np.asarray(x['force_N'])[:,p].tolist()
    m['node_ids']=['p'+str(v) for v in rng.permutation(98)]
    m['member_ids']=['m'+str(v) for v in rng.permutation(336)]
    m['sensors']=[m['node_ids'][inv[x['node_ids'].index(q)]] for q in x['sensors']]
    for k in ['fixed','free']:
        a=np.array(x[k])
        m[k]=np.sort(3*inv[a//3]+a%3).tolist()
    return m,dict(o,model=token(m),nodes=m['sensors']),np.argsort(r)

def call(x,o,kind):
    t=time.perf_counter()
    payload=json.dumps([x,o],allow_nan=False,separators=(',',':')).encode()
    encode_ms=1e3*(time.perf_counter()-t)
    t=time.perf_counter()
    argv=[sys.executable,'-I','-B',str(D/'worker.py')]
    proc=subprocess.run(argv,input=payload,capture_output=True,timeout=180,cwd=D/'visible')
    wall=1e3*(time.perf_counter()-t)
    if proc.returncode:raise RuntimeError(proc.stderr.decode(errors='replace'))
    data=dict(np.load(io.BytesIO(proc.stdout),allow_pickle=False))
    info=json.loads(str(data.pop('info')))
    info.update(cmd=argv,encoding_ms=encode_ms,wall_with_transport_ms=wall,input_bytes=len(payload),
                output_bytes=len(proc.stdout),stdin_sha=sha(payload),finished=now())
    dump('logs/worker_'+kind+'.json',info)
    return data
def main():
    x=obj('visible/model.json');o=obj('visible/observations.json')
    data=call(x,o,'primary')
    np.savez_compressed(D/'predictions.npz',**data)
    paths=['worker.py','mechanics.py','infer.py','visible/model.json','visible/observations.json','predictions.npz']
    dump('submission.json',dict(submitted=now(),files={p:stamp(p) for p in paths},n=len(data['ms'])))
    m,b,inv=permute(x,o)
    other=call(m,b,'permuted')
    checks=[]
    for j in range(len(data['d0'])):
        errs={k:np.max(np.abs(data[k][j]-other[k][j,inv])) for k in ['d_hat','residual']}
        same=all(np.array_equal(data[k][j],other[k][j,inv]) for k in ['best','top']) and data['alarm'][j]==other['alarm'][j]
        checks.append(dict(row=j+1,same_decision=int(same),max_dd=errs['d_hat'],max_dr=errs['residual'],
                           passed=int(same and max(errs.values())<1e-7)))
    table('verification/permutation.csv',checks)
    need(all(c['passed'] for c in checks),'renumber')
    print('permutation',len(checks),max(c['max_dd'] for c in checks),max(c['max_dr'] for c in checks))
    return dict(n=len(checks),submitted=stamp('submission.json'),p50_p95_ms=np.percentile(data['ms'],[50,95]))

