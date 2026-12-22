"""Fixed-rule, all-member development sensitivity. Generation, anonymous ranking and scoring are separate."""
from driver import *
from core import *
from learner import weights
from residual import logits
import collections
methods=[('A0',0),('Simple',0),('P10',0),('U3',0),('M3',0),('Role3',0),('R3',11),('R3',29),('R3',47)]
labels=[a if not s else a+'_'+str(s) for a,s in methods]
P=Path('census')
def identity():
    return code('census_plan.md source.py census_score.py plan.md config.json run.py core.py single.py residual.py learner.py evaluation/receipt.json evaluation/thresholds.csv training/11/done.json training/29/done.json training/47/done.json')
def bind():
    q=obj('evaluation/receipt.json')
    assert q['outputs']['cases']==sha('evaluation/cases.csv') and q['outputs']['thresholds']==sha('evaluation/thresholds.csv')
    validate(obj('evaluation/submitted.json')['files'])
def forward(y,t,a,rho,lp,W):
    # Single-case only. The simulator's member and severity are unavailable here.
    z=np.linalg.norm(y);tol=1.e-7+1e-10*z;out=[]
    b=t@y;c,d,g,u=project(a,b,rho)
    rr=np.linalg.norm(y-c[:,None]*t,axis=1)
    rr10=np.linalg.norm(y-t*(.10/(1.-.1*rho))[:,None],axis=1)
    idx=groups(-rr10,10,tol)[0];full=np.arange(len(t))
    def item(score,top,count,valid,d):
        pos=np.full(3,-1,dtype=int);pos[:len(top)]=top
        head=top[0] if count==1 else -1
        return [score,int(valid),*pos,head,d[head] if head>=0 else 0.]
    for qual,ids,ds in [(rr,full,d),(rr10,full,np.full(len(t),.1)),(rr,idx,d)]:
        if len(ids):
            r=qual[ids];ix,num=groups(-r,3,tol);a0=r.min()
            out.append(item(max(z*z-a0*a0,0.),ids[ix],num,z-a0>tol,ds))
        else:out.append([0.,0,-1,-1,-1,-1,0.])
    lu,lm=evidence(a,b,rho)
    ft=feature(a,b,rho,lu,lm)
    for merit in [lu,lm,lm+lp]+[logits(w,(ft,lm)) for w in W]:
        keep,num=groups(merit,3)
        score=logsumexp(merit[keep])-np.log(len(t)) if len(keep) else -1e100
        out.append(item(score,keep,num,len(keep)>0 and np.max(g)>1e-14,d))
    return np.array(out)
def check_rows():
    gold=collections.defaultdict(dict)
    for p in (pin_b('eval/cases.csv'),'evaluation/cases.csv'):
        for r in read(p):
            k=r['method'],int(r['seed'])
            if k in methods and r['pool']=='dev' and r['scope'] in ('primary','healthy','strong'):
                gold[r['g']][int(r['row']),k]=[r[x] for x in ('score','tol_ok','top','first','rate')]
    assert all(len(a)==72*len(methods) for a in gold.values()) and len(gold)==30
    return gold
def validate_fast(g,x,lookup,lp,W,records):
    v=load_y(g,x);ids=x['member_ids'];peak=0.;count=0
    for j in sorted(set(k[0] for k in records)):
        y,_=obs(v,j)
        t,a=lookup[tuple(v['sigma_mm'][j])]
        values=forward(y,t,a,x['rho'],lp,W)
        for method,(s,ok,i,k,l,h,d) in zip(methods,values):
            prev=records[j,method]
            peak=max(peak,abs(float(prev[0])-s))
            assert bool(int(prev[1]))==bool(ok)
            assert set(prev[2].split('|') if prev[2] else [])==set(ids[int(o)] for o in (i,k,l) if o>=0)
            assert prev[3]==(ids[int(h)] if h>=0 else '')
            if prev[3]:assert abs(d-float(prev[4]))<2e-10
            count+=1
    assert peak<1e-7,peak
    return peak,count
def generate(chunk):
    assert chunk in range(4)
    src=identity();W0,receipt=weights();gold=check_rows()
    rows=[]
    for g in split:
        if int(g)<25 or (int(g)-25)%4!=chunk:continue
        name=P/(g+'.json')
        if name.exists():
            old=obj(name)
            assert old['source']==src and old['predictions']==sha(P/(g+'.npy'))
            rows.append(old['row']);continue
        x=graph(g);m=len(x['rho']);lp=prior(x);f=int(split[g]['fold'])
        W=[W0[k,f] for k in cfg['seeds']]
        cache={tuple(sc):signal(x,np.sqrt(2.)*sc) for sc in (x['sigma'],np.array([.01,.01]))}
        mx,n=validate_fast(g,x,cache,lp,W,gold[g])
        rng=np.random.default_rng(np.random.SeedSequence([912031,int(g)]))
        init=clock()
        z=rng.standard_normal((m,2,2*len(x['pick'])))
        diff=(z[:,1]-z[:,0])/np.sqrt(2.)
        arr=np.zeros((2,2,m,len(methods),7),dtype='float64')
        for ni,sc in enumerate((x['sigma'],np.array([.01,.01]))):
            t,a=cache[tuple(sc)]
            for di,d in enumerate((.10,.25)):
                for i in range(m):
                    y=diff[i]+t[i]*(d/(1.-d*x['rho'][i]))
                    arr[ni,di,i]=forward(y,t,a,x['rho'],lp,W)
        assert np.isfinite(arr).all() and identity()==src
        b=io.BytesIO();np.save(b,arr,allow_pickle=False);put(P/(g+'.npy'),b.getvalue())
        row=dict(g=g,chunk=chunk,fold=f,m=m,observations=m*4,paired_reference_rows=n,max_error=mx,seconds=clock()-init,
            noise_hash=hashlib.sha256(z.tobytes()).hexdigest(),result_hash=sha(P/(g+'.npy')))
        rows.append(row)
        dump(name,dict(predictions=row['result_hash'],source=src,models=receipt,row=row,
             fields=['score','positive','k1','k2','k3','first','rate'],methods=labels,missing=-1,axes=['noise(main,fixed)','d(.10,.25)','bar_index','method','fields']))
        print(g,m,round(row['seconds'],2),flush=True)
    table(P/f'shard_{chunk}.csv',rows)
    return dict(shard=chunk,completed=len(rows),members=sum(k['m'] for k in rows))
def main():
    bind()
    if args[0]=='score':
        from census_score import aggregate
        return aggregate(P,methods,labels,identity())
    return generate(int(args[0]))
