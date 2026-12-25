"""Post-review sensitivity check. Run commit and score in separate isolated processes."""
import csv, hashlib, io, json, math, os, sys
from collections import Counter, defaultdict
from pathlib import Path

for env in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[env]='1'
import numpy as np

assert sys.dont_write_bytecode and sys.flags.isolated and __debug__
HERE=Path(__file__).resolve().parent
B=HERE.parents[1]
assert B.name=='T05b' and HERE==B/'exploration/mixture'
mode=sys.argv[1]
assert mode in ('commit','score')
priors={'M':2,'B':5,'BM':10}
shared=['submitted.csv','probes.csv','submission.json','node_commit.json','candidates_detail.npz','config.json']
holdout=['third_profiles.npz','graph.npz','truth.csv','third.csv','third.json']
enrolled=[HERE/'plan.md',HERE/'mixture.py']+[B/k for k in shared]
forecast=[HERE/k for k in ['actions.csv','weights.csv','commit.json']]
assessed=[HERE/k for k in ['errors.csv','summary.csv','score.json']]
allowed_read=set(enrolled+forecast+([B/k for k in holdout]+assessed if mode=='score' else []))
allowed_write=set(forecast if mode=='commit' else assessed)
read_paths=set()
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    wr=args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
    if p not in (allowed_write if wr else allowed_read):
        if p.is_relative_to(B.parents[2]) or wr:
            raise PermissionError(p)
    elif not wr:read_paths.add(p)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(paths):return {p.relative_to(B).as_posix():sha(p) for p in paths}
def write(p,data):
    if p.exists():assert p.read_bytes()==data,p.name
    else:
        with p.open('xb')as f:f.write(data)
def table(p,rows):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows);write(p,s.getvalue().encode())
def dump(p,obj):write(p,(json.dumps(obj,indent=2)+'\n').encode())
def rows(p):
    with p.open(encoding='utf8',newline='') as f:yield from csv.DictReader(f)
def readj(p):return json.loads(p.read_bytes())
def key(v):return (int(v['layout']),int(v['id']))
def member(v):return int(v['member'])
def filtered(name,method):
    return {key(v):v for v in rows(B/name) if v['method']==method}
def mech(a):return 'B' if a<6 else 'M' if a%6==0 else 'BM'
all_keys=[(l,i) for l in [8,72] for i in range(1344)]
def commit():
    hashes=digest(enrolled)
    frozen=readj(B/'submission.json')
    for k in ['submitted.csv','probes.csv','node_commit.json']:assert sha(B/k)==frozen[k]
    assert sha(B/'candidates_detail.npz')==readj(B/'node_commit.json')['candidates_detail.npz']
    V=filtered('submitted.csv','guide_V')
    assert sorted(V)==all_keys
    assert all(int(v['alarm']) for v in V.values() if v['status']=='screen_exhausted')
    support={(key(v),member(v)):v for v in rows(B/'probes.csv') if v['method']=='guide_V'}
    actions=[];weights=[]
    with np.load(B/'candidates_detail.npz',allow_pickle=False) as data:
        for l in (8,72):
            idx=data['idx_u'+str(l)]
            ll=data['ll_u'+str(l)]
            assert list(idx)==list(range(1,18))
            for i in range(1344):
                v=V[l,i];j=int(v['first'])
                use=v['status']=='local_positive' and v['pred']=='R'
                actions.append(dict(layout=l,id=i,branch='mixture' if use else 'unchanged',first=j,pred=v['pred'],status=v['status']))
                if not use:continue
                assert j>0 and v['alarm']=='1' and v['locref']=='0' and v['top']==str(j) and not v['d'] and not v['r']
                q=support[(l,i),j]
                assert q['status']=='multiple_classes'
                codes=[int(x)for x in q['support'].split('|')]
                assert len(set(map(mech,codes)))>1 and min(codes)>0
                vec=ll[i,j-1,np.array(codes)-1]
                raw=np.exp(vec-vec.max())/np.array([priors[mech(c)]for c in codes])
                w=raw/raw.sum()
                assert abs(w.sum()-1)<1e-13
                for c,x,y in zip(codes,vec,w):
                    weights.append(dict(layout=l,id=i,member=j,code=c,mechanism=mech(c),loglik=x,n_prior=priors[mech(c)],weight=y))
    table(forecast[0],actions);table(forecast[1],weights)
    payload=dict(inputs=hashes,outputs=digest(forecast[:2]),n_actions=len(actions),n_weights=len(weights),
                 mixtures={str(l):sum(v['layout']==l and v['branch']=='mixture' for v in actions)for l in (8,72)})
    dump(forecast[2],payload)
    print(payload['mixtures'],sha(forecast[2]))

def compare(err,base):
    d=err-base
    return 'better' if d< -1e-9 else 'worse' if d>1e-9 else 'tie'
def rms(x):return float(np.sqrt(np.mean(x*x)))
def score():
    hashes=readj(forecast[2])
    assert hashes['inputs']==digest(enrolled) and hashes['outputs']==digest(forecast[:2])
    actions={key(r):r for r in rows(forecast[0])}
    w=defaultdict(list)
    for r in rows(forecast[1]):w[key(r)].append((member(r),int(r['code']),float(r['weight'])))
    assert sorted(actions)==all_keys and set(w)=={k for k,v in actions.items()if v['branch']=='mixture'}
    assert readj(B/'third.json')['submission']==sha(B/'submission.json')
    cfg=readj(B/'config.json')
    with np.load(B/'third_profiles.npz',allow_pickle=False)as beam,np.load(B/'graph.npz',allow_pickle=False)as graph:
        x=beam['dx_mm'][...,0,0].reshape(336,18)
        assert beam['valid'].all()
        delta=x-x[:,[0]]
        T=graph['T'][graph['zz']].T
        X=delta[...,None]*T[:,None,:]
    assert X.shape==(336,18,72)
    zero=np.zeros(72)
    truth={int(v['id']):v for v in rows(B/'truth.csv')}
    names=['node','guide_V']
    pred={n:filtered('submitted.csv',n)for n in names}
    ref={n:filtered('third.csv',n)for n in names}
    out=[];max_gap=0.
    for l,i in all_keys:
        t=truth[i];j=member(t)
        y=X[j-1,6*int(t['di'])+int(t['ri'])]if j else zero
        base={}
        for n in names:
            v=pred[n][l,i];r=ref[n][l,i]
            assert r['result']!='failed'
            yh=X[int(v['first'])-1,6*cfg['d'].index(float(v['d']))+cfg['r'].index(float(v['r']))] if v['d'] and v['r'] else zero
            base[n]=float(r['increment_error_mm'])
            max_gap=max(max_gap,abs(base[n]-rms(y-yh)))
        a=actions[l,i];active=(l,i)in w
        err=base['guide_V']
        if active:
            assert ref['guide_V'][l,i]['healthy_fallback']=='1'
            assert {m for m,c,q in w[l,i]}=={int(a['first'])} and abs(math.fsum(q for m,c,q in w[l,i])-1)<1e-12
            err=rms(y-sum(X[m-1,c]*q for m,c,q in w[l,i]))
        out.append(dict(layout=l,id=i,member=j,mech=t['mech'],first=a['first'],branch=a['branch'],node_mm=base['node'],guide_mm=base['guide_V'],
                        mixture_mm=err,guide_vs_node=compare(base['guide_V'],base['node']),mix_vs_guide=compare(err,base['guide_V']),
                        mix_vs_node=compare(err,base['node'])))
    assert max_gap<1e-9
    table(assessed[0],out)
    summaries=[]
    for l in [8,72]:
        trials=[v for v in out if v['layout']==l]
        target=[v for v in trials if v['member']]
        health=[v for v in trials if not v['member']]
        used=[v for v in trials if v['branch']=='mixture']
        assert len(target)==1008 and len(health)==336
        groups={'all':trials,'targets':target,'healthy':health,'trigger':used}
        for event in ('better','tie','worse'):
            groups['trigger_guide_'+event]=[v for v in used if v['guide_vs_node']==event]
        for group,part in groups.items():
            n=len(part)
            total={k:math.fsum(r[k+'_mm'] for r in part)for k in ['node','guide','mixture']}
            counts={f'{k}_{event}':sum(v[k]==event for v in part)for k in ['mix_vs_guide','mix_vs_node','guide_vs_node'] for event in ('better','tie','worse')}
            summaries.append(dict(layout=l,group=group,n=n,triggered=sum(r['branch']=='mixture'for r in part),
                                  **{k+'_mean_mm':v/n if n else ''for k,v in total.items()},
                                  sum_guide_minus_node_mm=total['guide']-total['node'],sum_mix_minus_guide_mm=total['mixture']-total['guide'],**counts))
    table(assessed[1],summaries)
    dump(assessed[2],dict(commit=sha(forecast[2]),score_inputs=digest([B/k for k in holdout]),outputs=digest(assessed[:2]),
                          original_errors_checked=2*len(out),max_gap_mm=max_gap))
    print(len(out),max_gap,sha(assessed[2]))

if mode=='commit':commit()
else:score()
