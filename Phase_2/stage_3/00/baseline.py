"""00.1. Historical aggregates only. Run with -B, no -O."""
import csv, io, json, gzip, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product, combinations
import numpy as np

OUT=Path(__file__).resolve().parent
OLD=OUT.parents[1]/'stage_2'
SEEDS=('11','29','47')
if not __debug__: raise RuntimeError("assertions required")

def read(f):
    with (OLD/f).open(encoding='utf-8-sig',newline='') as h: return list(csv.DictReader(h))

def js(f):
    with (gzip.open(OLD/f) if f.endswith('.gz') else (OLD/f).open('rb')) as h: return json.load(h)

def save(f,rows,numeric=()):
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)
    data=buf.getvalue().encode('utf-8-sig')
    if numeric and (OUT/f).exists() and (OUT/f).read_bytes()!=data:
        # Compare only explicitly numeric outputs within tolerance. Keep stored bytes.
        old=read(OUT/f)
        new=list(csv.DictReader(io.StringIO(buf.getvalue())))
        assert len(old)==len(new) and list(old[0])==list(new[0])
        largest=0.
        for i,(a,b) in enumerate(zip(old,new)):
            for k,v in a.items():
                if v==b[k]: continue
                assert k in numeric and v and b[k],(i,k,v,b[k])
                diff=abs(float(v)-float(b[k]))/max(1,abs(float(v)))
                assert diff<=1e-12,(i,k,v,b[k])
                largest=max(largest,diff)
        print(f,'match, max scaled drift',largest)
        return
    verify(f,data)

def verify(f,data):
    dest=OUT/f
    if dest.exists():
        assert dest.read_bytes()==data, 'different result, preserved '+f
    else:
        with dest.open('xb') as h: h.write(data)
    print(f,hashlib.sha256(data).hexdigest())

def index(rows,*names):
    result={}
    for r in rows:
        k=tuple(r[n] for n in names)
        if len(k)==1: k=k[0]
        assert k not in result,k
        result[k]=r
    return result

def near(a,b):
    assert abs(float(a)-float(b))<1e-12,(a,b)

def mean(rows,k):
    return np.mean([float(r[k]) for r in rows])

parents=index(read('02/parents.csv'),'seat_id')
dev={t for t,r in parents.items() if r['role']=='dev'}
train={t for t,r in parents.items() if r['role']=='train'}
test={t for t,r in parents.items() if r['role']=='test'}
def subset(tags,d):
    return {t for t in tags if d in ('all',parents[t]['family'],parents[t]['scale'],
                 'ID' if parents[t]['scale']<='S3' else 'OOD') or (d=='small' and parents[t]['scale']<='S2')}

def audit():
    rows=[]
    assert len(parents)==len({v['parent'] for v in parents.values()})==200
    for role,tags,counts in [('train',train,[44,43,43,0,0]),('dev',dev,[6]*5),('test',test,[7,7,8,9,9])]:
        for i,n in enumerate(counts,1):
            cell=subset(tags,'S'+str(i))
            assert len(cell)==n
            rows.append(dict(kind='recount',source='02/parents.csv',role=role,domain='S'+str(i),parents=n,
                             **{f:len(subset(cell,f)) for f in ('F1','C1','C2')}))
    tr=index(read('03/training.csv'),'id')
    common=min(int(r['step']) for r in tr.values())
    assert common==5900
    assert {i for i,r in tr.items() if r['arm']+r['regime']=='0aH'}=={'0aH_130_'+s for s in SEEDS}
    for s,b in zip(SEEDS,[9900,10000,9600]):
        i='0aH_130_'+s
        r=tr[i]
        src='03/runs/'+i+'/history.csv'
        h=read(src)
        assert [int(v['step']) for v in h]==list(range(100,10001,100))
        assert int(r['step'])==10000 and r['size']==r['parents']=='130' and r['selection']=='18'
        best=min(h,key=lambda v:float(v['E']))
        near(best['E'],r['E'])
        assert int(best['step'])==int(r['beststep'])==b
        assert (b==10000 or float(h[-1]['E'])<float(h[-2]['E']))==(r['truncated']=='True')==(s=='29')
        for v in h:
            near(v['E'],mean([{'e':v[q]} for q in 'uNR'],'e'))
            rows.append(dict(kind='step',source=src,role='dev',domain='ID',parents=18,method='0aH',size=130,
                             seed=s,truncated_run=r['truncated'],selected=int(v['step'])==b,
                             **{k:v[k] for k in ('step','E','u','N','R')}))
    scores=defaultdict(list)
    for v in read('03/parents.csv'):
        if v['output']=='model': scores[v['id'],v['stage']].append(v)
    curves=index(read('03/curves.csv'),'stage','domain','arm','seed')
    assert len(curves)==128
    for stage,d,m in product(('common','best'),('ID','all','small','S1','S2','S3','S4','S5'),('0aP','0bP')):
        tags=subset(dev,d)
        base=dict(kind='size',source='03/parents.csv + 03/curves.csv',role='dev',domain=d,parents=len(tags),method=m,stage=stage)
        gains=[]
        for s in SEEDS:
            row=dict(base,seed=s)
            orig=curves[stage,d,m,s]
            for n in ('25','50','100','130'):
                i='_'.join([m,n,s])
                rec=tr[i]
                assert rec['parents']==rec['size']==n and rec['selection']=='18'
                z=index(scores[i,stage],'tag')
                assert set(z)==dev
                step=common if stage=='common' else int(rec['beststep'])
                assert all(int(v['step'])==step and v['seed']==s for v in z.values())
                e=mean([z[t] for t in sorted(tags)],'E')
                near(e,orig['E'+n])
                if d=='ID' and stage=='best': near(e,rec['E'])
                row['E'+n]=e
                row['step'+n]=step
                row['trunc'+n]=rec['truncated']
            g=(row['E100']-row['E130'])/row['E100']
            near(g,orig['g'])
            gains.append(g)
            rows.append(dict(row,g=g))
        g=np.median(gains)
        near(g,curves[stage,d,m,'median']['g'])
        rows.append(dict(base,seed='median',g=g))
        if d=='ID': print(stage,m,g)
    # Published totals only. Never join to historical response files.
    a=index([r for r in read('04/tables/ABCD.csv') if r['panel'] in ('A','D')],'panel','subset','method')
    by=index([r for r in read('04/tables/by_seed.csv') if r['panel'] in ('A','D')],'panel','subset','model')
    assert len(a)==264 and len(by)==660
    used=set()
    for p,d,m in a:
        r=a[p,d,m]
        ids=['LU'] if m=='LU' else [m+'_'+s for s in (('0',) if m.startswith('Classic') else SEEDS)]
        n=len(subset(test,d))
        loads=n*(30 if p=='A' else 1)
        assert [int(r[k]) for k in ('parents','loads','executions','failed')]==[n,loads,loads*len(ids),0]
        seeds=[]
        for i in ids:
            v=by[p,d,i]
            assert int(v['parents'])==n and int(v['cases'])==loads and int(v['failed'])==0
            used.add((p,d,i))
            seeds.append(v)
        for q in 'EuNR': near(mean(seeds,q),r[q])
        near(r['E'],np.mean([float(r[q]) for q in 'uNR']))
        rows.append(dict(kind='published_'+p,source='04/tables/ABCD.csv + by_seed.csv',role='excluded_test',
                  domain=d,parents=n,method=m,seed='|'.join(ids),loads=loads,executions=r['executions'],failed=0,
                  **{q:r[q] for q in 'EuNR'}))
        if d=='all' and m in ('0aH_130','0aP_130','0bP_130'):print(p,m,r['E'])
    assert used==set(by)
    save('inventory.csv',rows)

if __name__=='__main__': audit()
