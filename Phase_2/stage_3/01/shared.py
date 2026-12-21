"""Only use the archived 02 learning view and 03 training/development records."""
from pathlib import Path
import sys,io,csv,json,hashlib
from collections import Counter,defaultdict
from itertools import product
OUT=Path(__file__).resolve().parent
PHASE=OUT.parents[1]
SRC=PHASE/'stage_2'/'03'
sys.path.insert(0,str(SRC))
import train as tr
import ops as o
import numpy as np
from numpy.linalg import norm
if not __debug__: raise RuntimeError("Run without -O")
assert tr.R==SRC
seeds=tr.SEEDS
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def index(rs,key):
    a={}
    for r in rs:
        k=key(r)
        assert k not in a,k
        a[k]=r
    return a
def write(path,data):
    p=OUT/path
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        assert p.read_bytes()==data,('different existing result',path)
    else:
        with p.open('xb') as f:f.write(data)
def table(path,records):
    records=list(records)
    assert records
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,list(dict.fromkeys(k for r in records for k in r)))
    w.writeheader()
    w.writerows(records)
    write(path,buf.getvalue().encode('utf-8-sig'))
def store(path,**kw):
    b=io.BytesIO()
    np.savez_compressed(b,**kw)
    write(path,b.getvalue())
def close(x,y,tol=1e-10):
    np.testing.assert_allclose(x,y,rtol=tol,atol=tol,equal_nan=False)
def file03(p):
    assert sha(SRC/p)==manifest[p],p
    return SRC/p
manifest={r['path']:r['sha256'] for r in rows(SRC/'manifest.csv')}
plan=json.loads(file03('plan.json').read_bytes())
assert all(sha(SRC/k)==v for k,v in plan['code'].items())
assert plan['slots'][:38]==o.H and plan['floors']==o.FLOOR.tolist()
roster=index([r for r in rows(OUT.parent/'00/split_plan.csv') if r['kind']=='parent'],lambda r:r['seat_id'])
tags=o.read('cache/tags.json')
view=plan['views']
train=[tags[i] for i in view['130']]
select=[tags[i] for i in view['select18']]
dev=sorted(o.Library('dev').tags)
assert len(set(train))==130 and len(set(select))==18 and len(dev)==30
for tt,roles in [(train,['train']),(select,['select18']),(dev,['select18','diagnose12'])]:
    assert set(tt)=={t for t,r in roster.items() if r['role'] in roles}
assert set(tags)==set(train+dev) and len(tags)==160
log=index(rows(file03('training.csv')),lambda r:r['id'])
def info(t):
    return dict(tag=t,parent=roster[t]['parent'],family=roster[t]['family'],scale=roster[t]['scale'],bars=int(roster[t]['bars']))
def saved(arm,s):
    rid=f'{arm}H_130_{s}'
    r=log[rid]
    path=file03('runs/'+rid+'/weights.npz')
    assert r['weights_sha']==sha(path) and r['plan']==sha(SRC/'plan.json')
    with np.load(path) as f:
        W=[f['w'+str(i)] for i in range(len(f.files))]
    assert len(W)==(5 if arm=='0a' else 3) and all(len(w)==int(r['step'])//100 for w in W)
    return W
def boot(tt):
    g=defaultdict(list)
    for i,t in enumerate(tt): g[t.split('_')[1],t.split('_')[2]].append(i)
    assert min(map(len,g.values()))>=2
    rng=np.random.default_rng(3104)
    return np.column_stack([rng.choice(v,(2000,len(v))) for v in g.values()])
def interval(v,b):
    return np.quantile(v[b].mean(1),[.025,.975])


