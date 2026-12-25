"""T05b, archived single-structure replay. Each stage runs in a new isolated process."""
import csv,hashlib,io,os,sys,json,itertools,math,time,datetime
from collections import Counter,defaultdict
from pathlib import Path
for name in 'MKL_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS'.split():os.environ[name]='1'
import numpy as np,threadpoolctl,psutil
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
S=Path(__file__).resolve().parent;B=S.parent;ROOT=B.parents[2]
assert B==ROOT/'Phase_3/stage_1/T05b'
D=S/'data';D.mkdir(exist_ok=True)
stage=sys.argv[1]
stages=['project','select','issue','predict','evaluate']
assert stage in stages
log=S/'logs'/datetime.datetime.now().strftime(stage+'_%Y%m%d_%H%M%S_%f')
log.mkdir(parents=True)
start=time.perf_counter()
core=dict(project='candidates.csv issued.csv requests.csv',select='infer.py intervals.npz',issue='issued.csv',
          predict='infer.py intervals.npz candidates_detail.npz',evaluate='score.py submitted.csv scored.csv truth.csv candidates.csv results.csv')
inputs=dict(project='',select='nodes.csv G.csv',issue='requests.csv',predict='nodes.csv G.csv requests.csv V.csv',evaluate='submitted.csv requests.csv probes.csv ranking.csv')
outputs=dict(project='nodes.csv G.csv',select='requests.csv ranking.csv',issue='V.csv',predict='submitted.csv probes.csv',
             evaluate='results.csv paired.csv scored.csv confusion.csv failures.csv cases.csv groups.csv costs.csv exceptions.csv summary.json')
previous=stages[stages.index(stage)-1] if stage!='project' else None
local={S/'study.py',S/'plan.md'}
if stage=='evaluate':local.add(S/'evaluate.py')
base={B/f for f in core[stage].split()+['config.json']}
needed={D/f for f in inputs[stage].split()}
receipts={D/(s+'.json')for s in stages[:stages.index(stage)]}
target={D/f for f in outputs[stage].split()+[stage+'.json']}
allowed=base|local|needed|receipts|{B/'manifest.csv'}
events=[]
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    writing=bool(args[2]&(os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    if not writing and not p.is_relative_to(ROOT):return
    permitted=p.resolve()==p and (p in target or p.parent==log or (not writing and p in allowed))
    events.append([p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT)else str(p),'w' if writing else 'r',int(permitted)])
    if not permitted:raise PermissionError(p)
sys.addaudithook(guard)
def read(f):
    with f.open(encoding='utf-8-sig',newline='')as stream:return list(csv.DictReader(stream))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hashes(paths):return {p.relative_to(B).as_posix():sha(p)for p in sorted(paths)}
def save(p,blob):
    if p.exists():assert p.read_bytes()==blob,p
    else:
        with p.open('xb')as f:f.write(blob)
def table(path,rows,cols=None):
    w=io.StringIO(newline='');wr=csv.DictWriter(w,fieldnames=cols or list(rows[0]));wr.writeheader();wr.writerows(rows)
    save(path,w.getvalue().encode())
def dump(p,x):save(p,(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def load(p):
    with np.load(p,allow_pickle=False)as a:return dict(a)
def ids(a):return '|'.join(str(int(x))for x in a)
def unpack(a):return list(map(int,a.split('|')))if a else []
def mechanism(d,r):return ('BM'if d else 'B')if r else ('M'if d else 'H')
def code(p):exec(compile(p.read_bytes(),str(p),'exec'),globals())
def sensor(keys,names):
    # Only the two projection processes can open the original multiplexed file.
    data={}
    with (B/'issued.csv').open(encoding='utf8',newline='')as stream:
        for v in csv.DictReader(stream):
            k=(int(v['id']),int(v['member']))
            if k not in keys:continue
            assert k not in data
            data[k]={n:v[n] for n in names}
    return [dict(id=i,member=j,**data.get((i,j),{n:('0'if n=='qc'else '')for n in names}))for i,j in sorted(keys)]
def records(name):return {(int(v['id']),int(v['member'])):v for v in read(D/name)}
def get(kind,i,j,values,boxes):
    v=values.get((i,j))
    if not v or v['qc']!='1':return 'not_issued',[]
    try:return use_request(kind,j,{n:float(v[n]) for n in channels[kind]},boxes)
    except (TypeError,KeyError,ValueError,OverflowError):return 'bad_input',[]
def project():
    nodes=[v for v in read(B/'candidates.csv')if v['layout']=='72' and v['known']=='0']
    assert [int(r['id']) for r in nodes]==list(range(1344))
    keys={(int(v['id']),j)for v in nodes for j in unpack(v['top'])}
    approved={(int(v['id']),int(v['member']))for v in read(B/'requests.csv') if v['layout']=='72'and v['policy']=='guide'}
    assert keys==approved and len(keys)==4032
    table(D/'nodes.csv',nodes);table(D/'G.csv',sensor(keys,['qc','G']))
def separate(bounds,a,b,pad):
    return bounds[a,1]+pad<bounds[b,0]-pad or bounds[b,1]+pad<bounds[a,0]-pad
def choose(pairs):
    maximum=max(pairs.values(),default=0)
    best=[j for j,v in pairs.items()if v==maximum]
    if maximum<=0:return 0,'zero'
    if len(best)!=1:return 0,'tie'
    return best[0],'unique'
def select():
    boxes=load(B/'intervals.npz');obs=records('G.csv')
    assert choose({1:1,2:1,3:0})==(0,'tie') and choose({1:0})==(0,'zero')
    assert not separate(np.array([[0.,1.],[3.,5.]]),0,1,1.)
    assert separate(np.array([[0.,1.],[3.01,5.]]),0,1,1.)
    ranking=[];picks=[]
    for v in read(D/'nodes.csv'):
        i=int(v['id']);rods=unpack(v['top']);points={}
        for j in rods:
            status,ok=get('G',i,j,obs,boxes)
            diff=[(a,b)for a,b in itertools.combinations(ok,2)if mechanism(*divmod(a,6))!=mechanism(*divmod(b,6))]
            sep=[(a,b)for a,b in diff if boxes['supported'].all() and separate(boxes['V'][j-1],a,b,boxes['pad_V'][j-1])]
            points[j]=len(sep)
            ranking.append(dict(id=i,member=j,G_status=status,G_support=ids(ok),different=len(diff),points=len(sep),
                disjoint='|'.join(str(a)+'-'+str(b)for a,b in sep)))
        winner,why=choose(points);leaders=unpack(v['leads']);j=leaders[0] if len(leaders)==1 else 0
        assert j in [0]+rods and winner in [0]+rods
        picks.append(dict(id=i,top=v['top'],alarm=v['alarm'],points=ids(points.values()),reason=why,pair=winner,matched=j if winner else 0,first=j))
    table(D/'ranking.csv',ranking);table(D/'requests.csv',picks)
    print(Counter(r['reason']for r in picks),hashlib.sha256(''.join(str(r['id'])+','+str(r['pair'])+'\n'for r in picks).encode()).hexdigest())
def issue():
    keys={(int(r['id']),int(r[name]))for r in read(D/'requests.csv')for name in ['pair','matched','first'] if int(r[name])}
    table(D/'V.csv',sensor(keys,['qc','V_m','V_x','Y']))
def predict():
    boxes=load(B/'intervals.npz');g=records('G.csv');v=records('V.csv')
    with np.load(B/'candidates_detail.npz',allow_pickle=False)as data:ll,indices=data['ll_u72'],data['idx_u72']
    nodes=read(D/'nodes.csv');picks=read(D/'requests.csv')
    assert len(nodes)==len(picks)==1344
    out=[];logp=[];timing=[]
    for node,req in zip(nodes,picks):
        assert node['id']==req['id'] and node['top']==req['top']
        i=int(req['id']);rods=unpack(node['top'])
        for mode in ['pair','matched','first','G_check']:
            tick=time.perf_counter_ns()
            winner=int(req.get(mode,0));assert not winner or winner in rods
            observations=[]
            for j in rods:
                state,support=get('G',i,j,g,boxes);cost=6;kind='G';reason=''
                if j==winner:
                    vs,vsup=get('V',i,j,v,boxes)
                    if vs in ('bad_input','bad_packet','not_issued'):reason=vs
                    else:state,support,kind,cost=vs,vsup,'V',156
                observations.append((j,state,support,cost))
                logp.append(dict(id=i,layout=72,method=mode,member=j,kind=kind,status=state,support=ids(support),reads=cost,fallback=reason))
            r=decide(node,mode,observations,ll[i],indices)
            assert r['alarm']>=int(node['alarm']) and set(unpack(r['top']))<=set(rods)
            assert 288+r['reads']<=456
            if not winner and mode!='G_check':assert r['reads']==18
            out.append(r)
            timing.append(dict(id=i,method=mode,decode_ns=time.perf_counter_ns()-tick))
    table(log/'performance.csv',timing)
    table(D/'submitted.csv',out);table(D/'probes.csv',logp)
def launch():
    assert sha(B/'manifest.csv')=='48f1e9c44994c9aab140e33e2e58850896053e7559411b932c237e341195c045'
    inventory={v['path']:v['sha256']for v in read(B/'manifest.csv')}
    for p in base:assert sha(p)==inventory[p.name],p
    # Verify the chain without reading forbidden records from other stages.
    archive={}
    for s in stages[:stages.index(stage)]:
        p=D/(s+'.json');r=json.loads(p.read_bytes())
        assert r['stage']==s and r['parent']==archive.get('last')
        for n,h in r['outputs'].items():archive[n]=h
        assert r['inputs']['K5b_supplement/plan.md']==sha(S/'plan.md')
        assert r['inputs']['K5b_supplement/study.py']==sha(S/'study.py')
        archive['last']=sha(p)
    for n,h in hashes(needed).items():assert archive[n]==h
    globals()['cfg']=json.loads((B/'config.json').read_bytes())
    globals()['ds']=np.array(cfg['d']);globals()['rs']=np.array(cfg['r'])
    if stage in ('select','predict'):code(B/'infer.py')
    if stage=='evaluate':code(B/'score.py');code(S/'evaluate.py')
    globals()[stage]()
    dump(D/(stage+'.json'),dict(stage=stage,parent=archive.get('last'),inputs=hashes(local|needed|base),
        outputs=hashes(target-{D/(stage+'.json')})))
status=False;before=threadpoolctl.threadpool_info()
try:
    assert before and all(x['num_threads']==1 for x in before)
    launch();status=True
finally:
    after=threadpoolctl.threadpool_info()
    table(log/'access.csv',[dict(path=k,action=m,allowed=n)for k,m,n in events],['path','action','allowed'])
    dump(log/'session.json',dict(phase=stage,ok=status,threads=[a['num_threads']for a in before+after],blocked=sum(1-n for k,m,n in events),
        wall_s=time.perf_counter()-start,peak_MiB=psutil.Process().memory_info().peak_wset/2**20,
        access=sha(log/'access.csv'),python=sys.version,numpy=np.__version__))
    print(log.name,status)
    assert after and all(x['num_threads']==1 for x in after)
