"""K4a strain recheck. No imports from the worktree. Run in two separate processes."""
import os, sys, csv, json, time, datetime as dt, io, hashlib, traceback, platform
from pathlib import Path
from collections import defaultdict
for key in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import numpy as np, scipy, psutil
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_info
if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode):raise SystemExit('use python -I -B')
D=Path(__file__).resolve().parent;P=D.parents[1];S=P.parent
R=P/'revision/strain/run02';A=S/'T03-A/registry'
task=sys.argv[1];assert task in ('physical','score')
gs=range(25,55);clock=time.perf_counter
now=lambda:dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
start=clock()
tag=task+'_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
events=[];pins={}
def sha(b):return hashlib.sha256(b).hexdigest()
def guard(ev,args):
    if ev!='open' or not isinstance(args[0],(bytes,str)):return
    path=Path(os.path.abspath(os.fsdecode(args[0])))
    w=bool(args[2]&(os.O_APPEND|os.O_WRONLY|os.O_TRUNC|os.O_CREAT|os.O_RDWR))
    if not w and S.parents[1] not in path.parents:return
    ok=path.parent==D or (not w and path in allowed)
    events.append([now(),str(path.relative_to(S)) if S in path.parents else str(path),int(w),int(ok)])
    if not ok:raise PermissionError(str(path))
def read(p):
    assert p in allowed or p.parent==D
    data=p.read_bytes();v=sha(data)
    if p in pins:assert v==pins[p],p
    log['inputs'][p.relative_to(S).as_posix()]=v
    return data
def rows(p):return list(csv.DictReader(io.StringIO(read(p).decode('utf-8-sig'))))
def arrays(p):
    with np.load(io.BytesIO(read(p)),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def save(name,b):
    p=D/name
    if p.exists():assert p.read_bytes()==b,name
    else:
        with p.open('xb') as f:f.write(b)
    log['outputs'][name]=sha(b)
def table(name,t,fields=None):
    buf=io.StringIO();w=csv.DictWriter(buf,fields or list(t[0]),lineterminator='\n')
    w.writeheader();w.writerows(t);save(name+'.csv',buf.getvalue().encode('utf-8-sig'))
def setup():
    for p,digest in [(P/'manifest.csv','ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf'),(P/'revision/index.csv','170d5d6528889dc01beb97a32295b04565325e436ca98361e4c5dfb9d6f02f09')]:
        pins[p]=digest
        for r in rows(p):pins[P/r['file']]=r['sha256']
    for g in gs:pins[A/f'{g}.npz']=json.loads(read(P/'config.json'))['inputs'][f'stage_1/T03-A/registry/{g}.npz']
    read(D/'plan.md');read(D/'repeat.py')
    assert allowed<=pins.keys()
def geometry(x,order,perm,flip):
    xyz=x['xyz_m'][order];n=len(xyz);j=perm
    inv=np.argsort(order);edge=inv[x['connectivity'][j]]
    edge[flip]=edge[flip,::-1]
    m=len(edge)
    v=xyz[edge[:,1]]-xyz[edge[:,0]];L=np.linalg.norm(v,axis=1);v/=L[:,None]
    assert np.max(abs(L-x['length_m'][j]))<1e-10 and np.min(L)>0
    k=(x['area_m2']*x['E_Pa'])[j]/L
    keys=[tuple(sorted((tuple(xyz[a]),tuple(xyz[b])))) for a,b in edge]
    assert len(set(keys))==len(keys) and len(set(map(tuple,xyz)))==n
    dof=(3*edge[:,:,None]+np.arange(3)).reshape(m,6)
    signs=np.concatenate((-v,v),axis=1)
    gfree=np.zeros(3*n,bool);gfree[x['free']]=True
    free=np.flatnonzero(gfree.reshape(-1,3)[order].ravel())
    B=coo_matrix((signs.ravel(),(np.repeat(np.arange(m),6),dof.ravel())),shape=(m,3*n)).tocsr()[:,free]
    i=np.repeat(dof,6,axis=1).ravel();l=np.tile(dof,(1,6)).ravel()
    data=(signs[:,:,None]*signs[:,None,:]*k[:,None,None]).ravel()
    K=coo_matrix((data,(i,l)),shape=(3*n,3*n)).tocsc()[free,:][:,free]
    lu=splu(K,permc_spec='MMD_AT_PLUS_A')
    f=x['force'].reshape(2,n,3)[:,order].reshape(2,-1).T[free]
    U=lu.solve(f);strain=B@U
    assert np.linalg.norm(K@U-f)<1e-8*np.linalg.norm(f)
    potential=strain**2*k[:,None];share=(potential/potential.sum(0)).mean(1)
    incident=defaultdict(set)
    for ii,(a,b) in enumerate(edge):incident[a].add(ii);incident[b].add(ii)
    energy=[];used=set();bucket=share.round(12)
    for node in inv[x['pick']]:
        options=incident[node]-used
        a=min(options,key=lambda ix:(-bucket[ix],keys[ix]))
        energy.append(a);used.add(a)
    return np.array(energy),share,keys,L,v,lu,B,k,strain
def fit(X,x,h,ids):
    assert np.isfinite(x).all() and len(x)==X.shape[1]
    norm=np.linalg.norm(x);tol=1e-7+1e-10*norm
    aa=np.einsum('ij,ij->i',X,X);b=X@x
    cap=.8/(1-.8*h)
    c=np.minimum(cap,np.maximum(0,np.divide(b,aa,out=np.zeros_like(aa),where=aa*cap**2>1.e-14)))
    d=c/(1+c*h)
    r=np.linalg.norm(X*c[:,None]-x,axis=1);o=np.argsort(r)
    size=np.count_nonzero(r<=r[o[0]]+tol);n=0
    while n<3:
        end=np.count_nonzero(r<=r[o[n]]+tol)
        if end>3:break
        n=end
    top=o[:n]
    return dict(first=ids[o[0]] if size==1 else '',rate=d[o[0]] if size==1 else '',group_n=size,top='|'.join(ids[top]),amplitudes='|'.join(map(str,d[top])),
                score=max(0.,norm**2-r[o[0]]**2),tol_ok=int(norm-r[o[0]]>tol))
def physical():
    stats=[];channels=[];pred=[];times=[];tests=[]
    key=lambda r:(int(r['g']),int(r['row']))
    layout=rows(R/'layout.csv');gauges=rows(P/'gauges.csv')
    truth={key(r):r for r in rows(P/'truth.csv')}
    eps={key(r):r for r in rows(R/'noise.csv')}
    streams={key(r):r for r in rows(P/'streams.csv')}
    for g in gs:
        t=clock()
        x=arrays(A/f'{g}.npz');q=arrays(R/f'packet{g}.npz')
        m=len(x['member_ids']);ids=x['member_ids'];p=len(x['pick']);n=len(x['xyz_m'])
        assert np.array_equal(ids,q['ids']) and np.array_equal(q['h'],x['rho']) and np.array_equal(q['T'],x['T']) and np.array_equal(q['s'],x['sigma'])
        assert set(q['row'])=={r for gg,r in truth if gg==g}
        labels=list(ids);ref=[r for r in layout if int(r['g'])==g];oldrows=[r for r in gauges if int(r['g'])==g]
        old=np.array([labels.index(r['member']) for r in oldrows])
        identity=np.arange(m);nat=np.arange(n);none=np.zeros(m,bool)
        new,weight,keys,L,v,lu,B,k,ext=geometry(x,nat,identity,none)
        assert [r['energy'] for r in ref]==list(ids[new]) and [r['legacy'] for r in ref]==list(ids[old])
        rank={a:i for i,a in enumerate(sorted(keys))}
        slot={keys[a]:i for i,a in enumerate(old)}
        common=set(old)&set(new)
        for i,(a,b,legacy,r) in enumerate(zip(old,new,oldrows,ref)):
            pt=tuple(x['xyz_m'][x['pick'][i]])
            assert pt in keys[a] and pt in keys[b] and pt==tuple(float(r[k]) for k in 'xyz')
            assert np.max(abs(v[a]-[float(legacy[t]) for t in ('dx','dy','dz')]))<1e-10
            def loc(j):return '|'.join(','.join(map(str,u)) for u in keys[j])
            assert loc(b)==r['energy_endpoints'] and loc(a)==r['legacy_endpoints']
            assert abs(float(r['energy_length_m'])-L[b])<1e-10 and abs(float(legacy['length_m'])-L[a])<1e-10
            assert rank[keys[b]]+1==int(r['energy_physical_rank']) and int(r['shared_noise'])==(b in common)
            assert abs(float(r['energy_share'])-weight[b])<1e-10
            axis=(np.array(keys[b][1])-keys[b][0])/L[b]
            channels.append(dict(g=g,point=i+1,member=ids[b],endpoints=loc(b),dx=axis[0],dy=axis[1],dz=axis[2],length_m=L[b],physical_rank=rank[keys[b]]+1,old=ids[a],old_slot=slot[keys[b]]+1 if b in common else '',common=int(b in common)))
        original=clock()-t
        rng=np.random.default_rng([40677,g]);node=rng.permutation(n);per=rng.permutation(m);full=~none
        for typ,ii,jj,flip in [('nodes',node,identity,none),('reverse',nat,identity[::-1],none),('bars',nat,per,none),('ends',nat,identity,full),('mix',node,per,rng.random(m)<.5)]:
            alt,w,locs,*_=geometry(x,ii,jj,flip)
            assert [locs[idx] for idx in alt]==[keys[a] for a in new]
            err=float(max(abs(w-weight[jj])))
            assert err<1e-10
            tests.append(dict(g=g,probe=typ,points=p,identical=int(np.sum(jj[alt]==new)),share_error=err))
        t=clock();sel=np.r_[old,new];rowsid=np.array([rank[keys[a]] for a in sel])
        # Compliance of each gauge with all bars. Reconstruct changed displacements with at most two independent RHS.
        infl=B@lu.solve(B[sel].T.toarray())
        U=infl[:,:,None]*(ext*k[:,None])[:,None,:]*(1e6/L[sel])[None,:,None]
        du=float(np.max(abs(U-q['U'])));assert du<1e-5
        prep=clock()-t;err=0.;Y=[]
        for ii,rid in enumerate(q['row']):
            r=truth[g,rid];s=streams[g,rid];expected=eps[g,rid]
            ix=[labels.index(r[a]) for a in ('member','member2') if r[a]]
            dy=np.zeros((2*p,2))
            if ix:
                fac=np.array([float(r[a]) for a in ('d','d2')][:len(ix)])*k[ix]
                aux=lu.solve(B[ix].T.toarray())
                red=np.diag(1/fac)-B[ix]@aux
                force=np.linalg.solve(red,ext[ix])
                dy=(B[sel]@(aux@force))*1e6/L[sel,None]
            stream=int(s['stream'])
            prior=np.random.default_rng([40403,g,stream]).standard_normal((2,p,2))
            allnoise=np.random.default_rng([404311,g,stream]).standard_normal((2,m,2))
            raw=np.stack([prior[:,slot[keys[a]]] if keys[a] in slot else allnoise[:,rank[keys[a]]] for a in sel],axis=1)
            assert sha(raw[:,:p].tobytes())==expected['old']==s['strain'] and sha(raw[:,p:].tobytes())==expected['new']
            Y.append(dy+5*(raw[1]-raw[0]))
            err=max(err,float(np.max(abs(Y[-1]-q['y'][ii]))))
        assert err<1e-5,err
        stats.append(dict(g=g,points=p,common=len(common),new=p-len(common),load_cases=2,current_scalars=4*p,healthy_scalars=4*p,channels=2*p,
                     template_error=du,observation_error=err,check_noise_rows=len(Y),setup_s=original,templates_s=prep,members=m))
        for condition,sl in [('strain',slice(None,p)),('energy',slice(p,None))]:
            X=(np.concatenate([q['T']/q['s'],U[:,sl]/5],axis=1)/np.sqrt(2.)).reshape(m,-1)
            for z,rid,y in zip(q['z'],q['row'],Y):
                start=clock()
                inp=np.r_[z/q['s'],y[sl]/5].ravel()/np.sqrt(2.)
                ans=fit(X,inp,q['h'],ids)
                ms=(clock()-start)*1000
                pred.append(dict(g=g,row=rid,condition=condition,**ans));times.append(dict(g=g,row=rid,condition=condition,ms=ms))
        print(g,du,err,flush=True)
    assert len(pred)==2400 and len(tests)==150 and len(channels)==1344
    table('physical',stats);table('directions',channels);table('probes',tests);table('predictions',pred);table(tag+'_timing',times)
    return dict(channels=len(channels),common=sum(r['common'] for r in stats),prediction_rows=len(pred),probes=len(tests),maximum_template=max(r['template_error'] for r in stats),maximum_observation=max(r['observation_error'] for r in stats),timing=tag+'_timing.csv')
allowed={P/'manifest.csv',P/'revision/index.csv',P/'config.json',P/'truth.csv'}
if task=='physical':
    allowed.update([A/f'{g}.npz' for g in gs]+[R/f'packet{g}.npz' for g in gs]+[R/'noise.csv',R/'layout.csv',P/'gauges.csv',P/'streams.csv'])
else:
    allowed.update([P/'split.csv']+[R/f'{n}.csv' for n in ['cases','thresholds','summary','paired','timing']])
log=dict(start=now(),job=task,command=[sys.executable,'-I','-B',*sys.argv],numpy=np.__version__,scipy=scipy.__version__,python=sys.version,cpu=platform.processor(),threads=threadpool_info(),inputs={},outputs={},ok=False)
sys.addaudithook(guard)
try:
    setup()
    assert all(r['num_threads']==1 for r in log['threads'])
    if task=='score':exec(compile(read(D/'ratios.py'),'ratios.py','exec'))
    log['result']=globals()[task]()
    log['after']=threadpool_info()
    assert all(r['num_threads']==1 for r in log['after'])
    log['ok']=True;print(log['result'])
except BaseException:
    log['error']=traceback.format_exc();raise
finally:
    snapshot=list(events)
    with (D/(tag+'_access.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['time','file','write','allowed']);w.writerows(snapshot)
    log.update(end=now(),seconds=clock()-start,peak_bytes=psutil.Process().memory_info().peak_wset,events=len(snapshot),blocked=sum(1-z[3] for z in snapshot),access_sha=sha((D/(tag+'_access.csv')).read_bytes()))
    with (D/(tag+'.json')).open('x',encoding='utf8') as f:json.dump(log,f,indent=2)
    print(tag,flush=True)
