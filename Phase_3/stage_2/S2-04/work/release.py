"""Final reporting pass. Preserve verbatim provisional tables and signed submissions."""
import os,io,sys,time,csv,json,hashlib,datetime,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,psutil,threadpoolctl
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
W=Path(__file__).resolve().parent
ROOT=W.parents[3]
rpt=W/'artifacts/report/g0/receipt.json'
receipt=W/'artifacts/release.json'
raw=W/'artifacts/raw_report'
opened=Counter()
start=time.perf_counter()
before=threadpoolctl.threadpool_info()
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    assert p.is_relative_to(W)
    opened[p.relative_to(W).as_posix()]+=1
sys.addaudithook(audit)
digest=lambda b:hashlib.sha256(b).hexdigest()
rel=lambda p:p.relative_to(W).as_posix()
def decode(b):return list(csv.DictReader(io.StringIO(b.decode('utf8'))))
def encode(rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()
def fresh(p,b):
    if p.exists():assert digest(p.read_bytes())==digest(b)
    else:
        with p.open('xb') as f:f.write(b)
def main():
    if receipt.exists():
        rec=json.loads(receipt.read_bytes())
        for k,h in rec['outputs'].items():assert digest((W/k).read_bytes())==h
        print('Release already verified. No recalculation.')
        return
    raw.mkdir(exist_ok=True)
    inputs={}
    outputs={}
    def read(p,h=None):
        b=p.read_bytes();s=digest(b)
        if h:assert h==s
        inputs[rel(p)]=s
        return b
    read(Path(__file__).resolve())
    read(W/'artifacts/audit/g0/receipt.json')
    rep=json.loads(read(rpt))['outputs']
    tables={}
    for name in ('recovery','summary','strata'):
        p=W/(name+'.csv')
        q=raw/p.name
        h=rep[p.relative_to(ROOT).as_posix()]
        if not q.exists():fresh(q,read(p,h))
        tables[name]=decode(read(q,h))
        outputs[rel(q)]=h
    rec=tables['recovery'];fix=[];idx=defaultdict(list)
    for r in rec:
        idx[r['scope'],r['method']].append(r)
        if r['coverage']=='0' and r['hi'] and float(r['d'])==.8 and float(r['hi'])==math.nextafter(.8,0.):
            assert float(r['lo'])<=.8
            fix.append({k:r[k] for k in ('group','g','j','row','scope','member','method','d','hi','coverage')})
            fix[-1].update(coverage_final=1)
            r['coverage']='1'
    assert all(float(z['hi'])>=.8-2e-16 for z in fix)
    for name in ('summary','strata'):
        for r in tables[name]:
            sub=idx[r['scope'],r['method']]
            if name=='strata':
                sub=[z for z in sub if '|'.join(z[k] for k in r['axis'].split('|'))==r['value']]
            assert len(sub)==int(r['n'])
            hits=[int(z['coverage']) for z in sub if z['coverage']!='']
            assert len(hits)==int(r['conditional_n'])
            if hits:
                r['coverage']=str(sum(hits));r['coverage_rate']=str(sum(hits)/len(hits))
            # Overflow here denotes a tied group crossing the budget, not rank k+1.
            r['overflow10']=str(sum(int(z['pool_n'])<10 and int(z['overflow'])>0 for z in sub))
    aligned=[]
    key=lambda r:(r['g'],r['j'])
    for scope in ('known','primary','strong','healthy','pair'):
        for target in ('0a-P','B11-S'):
            branches=('physics',target)
            def first(b):
                ret={}
                for m in ('zero',b+'1',b+'3',b+'5'):
                    for z in idx[scope,m]:
                        if int(z['same_precision']):ret.setdefault(key(z),z)
                return ret
            sets=[first(b) for b in branches]
            shared=sets[0].keys()&sets[1].keys()
            for b,data in zip((*branches,'closed'),[*sets,{key(z):z for z in idx[scope,'closed']}]):
                costs=[float(data[k]['online_ms']) for k in sorted(shared)]
                aligned.append(dict(scope=scope,comparator=target,branch=b,total=len(idx[scope,'closed']),
                    attained=len(data),matched=len(shared),median_ms=np.median(costs) if costs else '',
                    p95_ms=np.percentile(costs,95) if costs else '',
                    mean_fe=np.mean([int(data[k]['fe']) for k in sorted(shared)]) if costs else '',
                    mean_jac=np.mean([int(data[k]['jac']) for k in sorted(shared)]) if costs else ''))
    for name,values in [('coverage_corrections',fix),('matched_cost',aligned)]:
        p=W/(name+'.csv')
        fresh(p,encode(values));outputs[p.name]=digest(p.read_bytes())
    for name,rows in tables.items():
        p=W/(name+'.csv')
        b=encode(rows)
        if digest(p.read_bytes())!=digest(b):
            assert digest(p.read_bytes())==outputs[rel(raw/p.name)] and not p.is_symlink()
            temp=W/(name+'.staged')
            fresh(temp,b)
            os.replace(temp,p)
        assert digest(p.read_bytes())==digest(b)
        outputs[p.name]=digest(b)
    after=threadpoolctl.threadpool_info()
    assert before and all(r['num_threads']==1 for r in before+after)
    meta=dict(version='1.0.1',at=datetime.datetime.now().astimezone().isoformat(),coverage_changes=len(fix),
        inputs=inputs,outputs=outputs,opens=opened,seconds=time.perf_counter()-start,before=before,after=after,
        peak_mib=psutil.Process().memory_info().peak_wset/2**20)
    fresh(receipt,json.dumps(meta,indent=2).encode())
    print('coverage endpoints',len(fix),'matched cells',len(aligned))
main()
