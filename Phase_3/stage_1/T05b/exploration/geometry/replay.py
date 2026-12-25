"""Same-sample post-review G to V replay. No new instrumentation or access to third-load data."""
import csv, hashlib, io, json, math, os, sys
from collections import Counter
from pathlib import Path
for channel in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS'.split():
    os.environ[channel]='1'
import numpy as np
import threadpoolctl
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
D=Path(__file__).resolve().parent
R=D.parents[1]
assert D==R/'exploration/geometry' and R.name=='T05b'
inputs=set('infer.py config.json candidates.csv issued.csv intervals.npz'.split())
stage='G'
access=[]
def guard(event,args):
    if event!='open' or not isinstance(args[0],(bytes,str,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(R.parents[2]):return
    write=bool(args[2]&(os.O_RDWR|os.O_WRONLY|os.O_TRUNC|os.O_APPEND|os.O_CREAT))
    if p.parent==R and p.name in inputs and not write:
        access.append((stage,p.name))
    elif p.parent!=D:raise PermissionError(p)
sys.addaudithook(guard)
assert all(v['num_threads']==1 for v in threadpoolctl.threadpool_info())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def archive(name,data):
    p=D/name
    if p.exists():
        if p.read_bytes()!=data:raise ValueError('Differs from frozen replay: '+name)
    else:
        with p.open('xb')as f:f.write(data)
def table(name,rows):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    archive(name,stream.getvalue().encode())
def code(name):
    p=R/name;exec(compile(p.read_bytes(),str(p),'exec'),globals())
def unpack(s):return [int(v)for v in s.split('|')if v]
def ids(values):return '|'.join(str(int(v))for v in values)
def mechanism(d,r):return ('BM'if d else 'B')if r else ('M'if d else 'H')
cfg=json.loads((R/'config.json').read_bytes())
ds=np.asarray(cfg['d']);rs=np.asarray(cfg['r'])
code('infer.py')
with np.load(R/'intervals.npz',allow_pickle=False)as a:boxes=dict(a)
allnode=read(R/'candidates.csv')
node=[v for v in allnode if v['known']=='0']
def approved(kind,keys):
    # The original issued.csv is a union table. Use only approved columns of approved rows.
    records={}
    with (R/'issued.csv').open(encoding='utf-8-sig',newline='')as f:
        for r in csv.DictReader(f):
            k=(r['id'],int(r['member']))
            if k not in keys:continue
            assert k not in records and r['qc']=='1'
            records[k]=use_request(kind,k[1],{c:float(r[c])for c in channels[kind]},boxes)
    assert keys==records.keys()
    return records
def choose(scores,positive,alarm):
    eligible=[j for j in scores if j in positive or alarm]
    eligible.sort(key=lambda j:(j not in positive,-scores[j]))
    taken=[]
    while eligible:
        j=eligible[0]
        ties=[k for k in eligible if (j in positive)==(k in positive) and scores[j]-scores[k]<=cfg['tau']]
        if len(taken)+len(ties)>2:break
        taken.extend(ties)
        eligible=eligible[len(ties):]
    return taken
assert choose({1:3.,2:2.,3:2.},set(),True)==[1]
assert choose({1:3.,2:2.,3:2.},{3},False)==[3]
assert choose({1:3.,2:2.,3:1.},{3},True)==[3,1]
G=approved('G',{(v['id'],j)for v in node for j in unpack(v['top'])})
requests=[]
for r in node:
    rods=unpack(r['top']);i=r['id']
    terms=[G[i,j][0]for j in rods]
    positive=[j for j,state in zip(rods,terms)if state in ('exclusive','multiple_classes')]
    scores=dict(zip(rods,map(float,r['scores'].split('|'))))
    take=choose(scores,positive,int(r['alarm']))
    requests.append(dict(id=i,layout=r['layout'],node_alarm=r['alarm'],G_rods=r['top'],G_flags='|'.join(terms),
        V_rods=ids(take),G_positive=ids(positive),nV=len(take),reads=6*len(rods)+150*len(take)))
table('requests.csv',requests)
request_hash=sha(D/'requests.csv')
stage='V'
inputs.add('candidates_detail.npz')
req=read(D/'requests.csv')
V=approved('V',{(v['id'],j)for v in req for j in unpack(v['V_rods'])})
with np.load(R/'candidates_detail.npz',allow_pickle=False)as a:
    lik={k:a[k]for k in ('ll_u8','ll_u72','idx_u8','idx_u72')}
submitted=[]
for base,order in zip(node,req):
    layout=base['layout'];i=base['id']
    assert layout==order['layout'] and i==order['id']
    take=unpack(order['V_rods'])
    measurements=[]
    for j in unpack(order['G_rods']):
        if j in take:measurements.append((j,*V[i,j],156))
        else:measurements.append((j,*G[i,j],6))
    pred=decide(base,'staged_GV',measurements,lik['ll_u'+layout][int(i)],lik['idx_u'+layout])
    assert pred['reads']==int(order['reads'])<=318
    assert pred['alarm']>=int(base['alarm']) and set(unpack(pred['top']))<=set(unpack(base['top']))
    submitted.append(pred)
table('submitted.csv',submitted)
pred_hash=sha(D/'submitted.csv')
stage='score'
inputs.update(['truth.csv','submitted.csv','score.py','results.csv'])
code('score.py')
truth=read(R/'truth.csv')
baselines=['node','guide_G','guide_V']
previous=[r for r in read(R/'submitted.csv') if r['method']in baselines]
alarms={(r['layout'],r['id']):int(r['alarm'])for r in node}
assert all(int(r['alarm'])>=alarms[r['layout'],r['id']] for r in previous)
out=score(truth,previous+read(D/'submitted.csv'),allnode,[])
results=out['results.csv']
for r in results:
    assert int(r['healthy'])==336 and int(r['targets'])==1008
by_method={(r['layout'],r['method']):r for r in results}
for v in read(R/'results.csv'):
    if v['method'] not in baselines:continue
    r=by_method[v['layout'],v['method']]
    assert all(str(r[k])==v[k] for k in ('false_alarm','damaged_alarm','hit3','hit1','joint3','mech_reject','loc_reject','local_total','all_reads'))
table('results.csv',results)
table('scored.csv',[q for q in out['scored.csv']if q['method']=='staged_GV'])
table('failures.csv',[q for q in out['score_failures.csv']if q['method']=='staged_GV'])
s={(r['layout'],r['method'],r['id']):r for r in out['scored.csv']}
delta=[];budget=[]
for l in ['8','72']:
    x=by_method[l,'staged_GV'];y=by_method[l,'guide_V']
    part=[v for v in req if v['layout']==l]
    sizes=Counter(v['nV']for v in part)
    healthy={v['id']for v in truth if v['mech']=='H'}
    budget.append(dict(layout=l,total=len(part),none=sizes['0'],one=sizes['1'],two=sizes['2'],
        healthy=sum(int(v['reads'])for v in part if v['id']in healthy),local=x['local_total'],full=y['local_total'],
        local_ratio=y['local_total']/x['local_total'],combined_ratio=y['all_reads']/x['all_reads']))
    for m in baselines:
        for k in ['false_alarm','alarm','hit3','hit1','joint3','loc_reject','mech_reject']:
            cells=Counter()
            for t in truth:
                i=t['id']
                if (k=='false_alarm'and i not in healthy)or(k in ('alarm','hit3','hit1','joint3')and i in healthy):continue
                cells[s[l,m,i][k],s[l,'staged_GV',i][k]]+=1
            delta.append(dict(layout=l,baseline=m,event=k,n=sum(cells.values()),both0=cells[0,0],both1=cells[1,1],
                gained=cells[0,1],lost=cells[1,0],net=cells[0,1]-cells[1,0]))
table('paired.csv',delta)
table('cost.csv',budget)
access_before_hash=sorted(set(access))
receipt=dict(requests=request_hash,submission=pred_hash,access=access_before_hash,unique_G=len(G),unique_V=len(V),
    inputs={n:sha(R/n)for n in sorted(inputs)},outputs={n:sha(D/n) for n in ['plan.md','replay.py','cost.csv','paired.csv','results.csv','scored.csv','failures.csv']})
archive('receipt.json',(json.dumps(receipt,indent=2)+'\n').encode())
print(budget)
