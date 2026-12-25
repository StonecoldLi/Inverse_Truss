"""Only the evaluator opens the development truth keys. No trial inference here."""
from freeze import *

RECEIPT='1d348014b3de65d9528067d2e78f5e7780e45847b537ef5f9fd148f47dfe01f0'
META='17842df4fa74f6ee5a37fa1e56e3e5509f126beddDF56323300157659325558d'.lower()
SPLIT='c83ae41f0d3c62fcb0a9b8f2ef4fcb7f77567e32147d2fc93984ad2ca5f706fb'
PILOT='54bbe1a2b8993824d43f8bbd814ab2bdcfb0a58556118b7b8219b8661fd9231a'
def key(p):
    return p.relative_to(P).as_posix().replace('/','\\')
def archive():
    receipt=json.loads(read(W/'freeze_receipt.json','pins',pin=RECEIPT))
    for path,h in receipt['versions'].items():
        read(ROOT/path,'version',pin=h)
    for name,h in receipt['files'].items():
        blob=read(W/name,'frozen',pin=h)
        if name=='decisions.npz':
            with np.load(io.BytesIO(blob),allow_pickle=False) as z:
                a={k:z[k] for k in z.files}
    need(np.array_equal(a['row0'],np.arange(N,3*N)) and not receipt['keys_read'],'row mapping')
    meta=json.loads(read(R/'meta.json','input/output hashes,failures',pin=META))
    need(not meta['pilot'] and meta['failures']==0,'archive status')
    sim=json.loads(read(C/'simulation.json','input/output hashes',pin=meta['inputs'][key(C/'simulation.json')]))
    for name in ('keys.npz','submission.npz'):
        need(sim['outputs'][name]==meta['inputs'][key(C/name)],'archive versions')
    need(sim['outputs']['submission.npz']==receipt['submission']==PIN,'submission link')
    graph={int(r['g']):r for r in table(read(B/'S3-01/work/split.csv',
       'g,family,scale,cluster,members,fold,design,exposure',pin=SPLIT)) if r['primary30']=='1'}
    need(set(graph)==set(range(25,55)) and len({r['cluster'] for r in graph.values()})==30,'population')
    raw=read(C/'keys.npz','gs,truth,continuous [60000:]',pin=sim['outputs']['keys.npz'])
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        gs,t,d=[z[k][N:] for k in ('gs','truth','continuous')]
    need(gs.shape==t.shape==d.shape==(2*N,) and set(gs[:N])==set(gs[N:])==set(graph),'test rows')
    need((t[:N]==-1).all() and (d[:N]==0).all() and (t[N:]>=0).all()
         and ((d[N:]>=.1)&(d[N:]<=.25)).all(),'truth')
    m=np.array([int(graph[g]['members']) for g in gs])
    need((t<m).all() and (a['ids']<m[:,None,None]).all(),'member keys')
    raw=read(R/'errors.npz','ref,err,n0,n1,ed / B_cont',pin=meta['outputs']['errors.npz'])
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        for k in ('ref','err','n0','n1','ed'):
            x=z[k][:,:,1].copy()
            need(x.shape==(2*N,2) and np.isfinite(x).all() and (x>=0).all(),k)
            a[k]=x
    for k in ('ref','n0'):
        need((a[k][:N]==0).all() and np.array_equal(*a[k].T),k+' reference')
    for k,k0 in [('err','ref'),('n1','n0')]:
        i=~a['alarm']
        need((a[k][i]==a[k0][i]).all(),k+' withheld')
    a.update(g=gs,t=t,d=d,graph=graph,meta=meta,sim=sim)
    return a

def finish(build,stem,files,before,t0):
    need(before==pools(),'thread change')
    budget(t0)
    hashes={k:save(k,v,build) for k,v in files.items()}
    if build:
        hashes[stem+'_access.csv']=save(stem+'_access.csv',emit(ACCESS),True)
        save(stem+'_run.json',enc(dict(at=now(),elapsed=time.perf_counter()-t0,peak_bytes=peak(),
             python=sys.version,numpy=np.__version__,pools=before,sha256=hashes)),True)
    else:
        rec=json.loads((W/(stem+'_run.json')).read_bytes())
        need(all(rec['sha256'][k]==v for k,v in hashes.items()),'output hashes')
    budget(t0)
    print('PASS',stem,len(files),'outputs',round(time.perf_counter()-t0,3),'s',round(peak()/2**20,2),'MiB')

def start_run(names):
    need(sys.argv[1:] in ([],['--build']),'arguments')
    start=time.perf_counter()
    ACCESS.clear()
    pools()
    np.eye(3)@np.ones(3)
    before=pools()
    for p in ['archive.py']+names:read(W/p,'version')
    return bool(sys.argv[1:]),before,start
