"""617 (open design) / 618 (confirmation). A single axis at each admitted station."""
from evaluate import *
from plans import families
import multiprocessing as mp
R=OUT/'runs/individual'
rep=(1,2,3,4,6,8)
station_grid=(5,10,15,20,25,30,35,40,50,60,70,85,100)
orig={'cyl':(85,3),'sphere':(40,1),'flat':(15,1),'truss':(25,1)}
pilot=dict(key=617,n=[4000,0,4000]); independent=dict(key=618,n=[40000,30000,30000])
arms=['V','S','C']
def each():
 for family in orig:
  for g in families[family]:yield family,g
def rank(M,r):
    # Each admissible station has all three translations free.
    b=(.175/(1-.175*M.rho))**2*(M.N[:,:2]**2).sum(1)/(2*(1.25e-6)**2)
    # Marginal utility equals (1-exp(-I/16)) times remaining weight.
    n=len(M.z);gain=-np.expm1(-np.square(M.V[M.xyz.ravel()])*(r/16*b))
    remain=M.w.copy();active=np.ones(n,bool);ix=[]
    for k in range(n):
        obj=(gain@remain).reshape(n,3)
        obj[~active]=-np.inf
        i=int(np.argmax(obj));remain*=1.-gain[i];ix.append(i)
        active[i//3]=False
    u=M.xyz.ravel()[ix];assert len(np.unique(M.free[u]//3))==n
    return u
def order():
    R.mkdir(exist_ok=False)
    for s in ('sequence','pilot','keys','truth','scores','actions'):(R/s).mkdir()
    dump(R/'start.json',dict(created=time.strftime('%FT%T%z'),source=sha(__file__),registration=sha(DIR/'plans/17.md'),worker=sha(DIR/'src/invert.py'),pilot=pilot,independent=independent,
        rep=rep,station_grid=station_grid,orig=orig,designs=arms,model={g:sha(OUT/f'models/g{g}.npz') for f,g in each()}))
    t=time.time()
    for f,g in each():
        M=model(g);a={'Z':M.z}
        for r in rep:a[str(r)]=rank(M,r)
        np.savez(R/f'sequence/{g}.npz',**a)
        print('ranked',f,g,round(time.time()-t,2),flush=True)
    dump(R/'ordered.json',dict(start=sha(R/'start.json'),orders=frozen(R/'sequence','*.npz')))
def check_orders():
    t=readj(R/'ordered.json');start=readj(R/'start.json')
    assert sha(R/'start.json')==t['start'] and sha(DIR/'plans/17.md')==start['registration']
    assert start['worker']==sha(DIR/'src/invert.py')
    verify(R/'sequence','*.npz',t['orders'])
    for f,g in each():assert start['model'][str(g)]==sha(OUT/f'models/g{g}.npz')
def setup(M,seq,r,p,vertical=False):
    c=config(M,dict(axes='Z',sd=1.25*math.sqrt(1./r),pct=100))
    c.p=p;c.rows=seq['Z' if vertical else str(r)][:p]
    c.cols=c.rows;c.sig=c.sig[:p];c.cost=p*4*r
    assert len(c.rows)==p==len(np.unique(M.free[c.rows]//3))
    return c
def send(pc,M,c,y):
    T=template(M,c);pc.send(('new',(T,M.rho,M.w)))
    msg=pc.recv()
    if msg!='ready':raise RuntimeError(msg)
    z=[];sec=0.;h=hashlib.sha256()
    for Y in y:
        h.update(Y.tobytes())
        pc.send(('batch',(Y,'B',False)))
        a,dt=pc.recv()
        if isinstance(a,str):raise RuntimeError(dt)
        z.append(a);sec+=dt
    result={k:np.concatenate([q[k] for q in z]) for k in z[0]}
    assert all(np.isfinite(v).all() for v in result.values())
    return NS(**result),dict(template=tag(T),digest=h.hexdigest(),seconds=sec)
def run(fn):
    pc,cc=mp.Pipe();proc=mp.Process(target=worker_entry,args=(cc,));proc.start();cc.close();tic=time.time()
    try:
        for f,g in each():
            u=fn(pc,f,g)
            print(fn.__name__,f,g,round(time.time()-tic,2),u,flush=True)
    finally:
        if proc.is_alive():pc.send(('exit',None))
        proc.join();pc.close()
    assert proc.exitcode==0
def explore(pc,f,g):
    M=model(g)
    with np.load(R/f'sequence/{g}.npz') as fp:seq=dict(fp)
    token,st,t,d=roster(M,pilot,pilot['n'])
    n=len(t);L=len(M.z)
    ps=sorted(set(max((u*L+99)//100,3) for u in station_grid))
    err=rng(pilot['key'],36,g).standard_normal((n,2,len(M.free)))
    tests=[];accepted=[]
    for r in rep:
        if accepted and 4*ps[0]*r>min(q['cost'] for q in accepted):break
        def test(p):
            c=setup(M,seq,r,p)
            def sim():
                for i in range(0,n,384):
                    j=slice(i,i+384)
                    yield signal(M,c,t[j],d[j])+err[j][:,:,c.rows].reshape(len(d[j]),-1)
            a,meta=send(pc,M,c,sim())
            # Exploratory labels are visible only to the design-side evaluator, after inference.
            b=np.sort(a.score[st==0])[3839];hits=int(((a.score>b)&(st==2)&np.any(a.pre==t[:,None]+1,1)).sum())
            ok=hits>=3360
            q=dict(g=g,r=r,p=p,cost=4*p*r,hits=hits,ok=int(ok),threshold=b,**meta)
            tests.append(q)
            if ok:accepted.append(q)
            return ok
        j=len(ps)-1
        if not test(ps[j]):continue
        i=-1
        while j-i>1:
            h=(i+j)//2
            if test(ps[h]):j=h
            else:i=h
    tab(R/f'pilot/{g}.csv',tests)
    best=min(accepted,key=lambda q:(q['cost'],q['r'],-q['hits'])) if accepted else min(tests,key=lambda q:(-q['hits'],q['cost'],q['r']))
    basepct,base_r=orig[f];p=(basepct*L+99)//100
    q=dict(g=g,family=f,eligible=L,base_p=p,base_r=base_r,p=best['p'],r=best['r'],passes=best['ok'],pilot_hits=best['hits'],attempts=len(tests),
        source=best['template'],tested=sha(R/f'pilot/{g}.csv'))
    dump(R/f'pilot/{g}.json',q)
    return q['p'],q['r'],best['hits'],len(tests)
def select():
    check_orders();run(explore)
    a=[readj(R/f'pilot/{g}.json') for f,g in each()]
    tab(R/'selection.csv',a)
    dump(R/'selected.json',dict(ordered=sha(R/'ordered.json'),selection=sha(R/'selection.csv'),pilot=frozen(R/'pilot','*.csv'),code=sha(__file__)))
def configs(M,g):
    q=readj(R/f'pilot/{g}.json')
    with np.load(R/f'sequence/{g}.npz') as fp:seq=dict(fp)
    for h in arms:
        p,r=(q['p'],q['r']) if h=='C' else (q['base_p'],q['base_r'])
        yield h,setup(M,seq,r,p,h=='V'),r
def check_selection():
    check_orders();u=readj(R/'selected.json')
    assert u['ordered']==sha(R/'ordered.json') and u['selection']==sha(R/'selection.csv')
    verify(R/'pilot','*.csv',u['pilot'])
    for q in readt(R/'selection.csv'):
        g=int(q['g']);assert q=={k:str(v) for k,v in readj(R/f'pilot/{g}.json').items()}

if __name__=='__main__':globals()[sys.argv[1]]()
