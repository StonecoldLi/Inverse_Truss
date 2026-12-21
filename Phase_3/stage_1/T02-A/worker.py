"""Visible-only worker. Stdin JSON -> stdout NPZ. No targets or reference results."""
import os,sys,time,io,copy
from pathlib import Path
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import psutil,threadpoolctl,numpy as np
from scipy.optimize import minimize_scalar
d=Path(__file__).resolve().parent
opens=[]
def guard(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if p.is_relative_to(d.parents[2]):
            good=p==d/'mechanics.py' and not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
            opens.append([p.name,good])
            if not good:raise PermissionError(p.name)
sys.addaudithook(guard)
sys.path.insert(0,str(d))
from mechanics import *
PIN='02ee0f886f3bae0e98d8bb7058eb616dc31641763b3b3c5a919fc124b8ea399e'
def pools():
    np.eye(2)@np.eye(2)
    a=threadpoolctl.threadpool_info()
    check(a and all(r['num_threads']==1 for r in a),'single thread')
    return a
def accept(x,o):
    check(physical(x)==PIN,'physical registration')
    check(set(o)==set('model loads nodes axis unit sigma_mm baseline baseline_valid current current_valid'.split()),'observation fields')
    check(o['model']==token(x),'model link')
    check(o['loads']==loads and o['nodes']==x['sensors'],'load or points')
    check(o['unit']=='mm' and o['axis']=='Z','unit or channel')
    check(o['sigma_mm']==x['sigma_mm'],'sigma')
    for k,shape in [('baseline',(72,2)),('current',(len(o['current']),72,2))]:
        v=np.array(o[k]);mask=np.array(o[k+'_valid'])
        check(v.shape==mask.shape==shape and mask.dtype.kind=='b' and mask.all(),'full Z mask')
        check(v.dtype.kind in 'iuf' and np.isfinite(v).all() and
              all(type(q) in (int,float) for q in np.array(o[k],object).flat),'finite values')
    s=Structure(x)
    check(np.max(abs(s.sigma-x['sigma_mm']))<1.e-12 and np.max(abs(s.base-o['baseline']))<1.e-8,'same load baseline')
    return s
def controls(x,o):
    mini={k:(v[:1] if k in ('current','current_valid') else v) for k,v in o.items()}
    tests={}
    for case,why in [('units','unit or channel'),('channel','unit or channel'),('reverse','load or points'),
                     ('hidden','observation fields'),('mask','full Z mask'),('swap baseline','same load baseline'),
                     ('length','length'),('E','material'),('support','physical registration'),('force','physical registration'),
                     ('permuted layout','physical registration'),('subset','sensors'),('foreign','model keys')]:
        m,b=copy.deepcopy((x,mini))
        if case=='units':b['unit']='m'
        if case=='channel':b['axis']='X'
        if case=='reverse':b['loads'].reverse()
        if case=='hidden':b['state']=0
        if case=='mask':b['current_valid'][0][0][0]=False
        if case=='swap baseline':b['baseline']=[r[::-1] for r in b['baseline']]
        if case=='length':m['xyz_m'][0][0]*=1000
        if case=='E':m['E_Pa'][0]*=-1
        if case=='support':
            i=m['fixed'].index(next(v for v in m['fixed'] if v%3==0))
            j=m['free'].index(next(v for v in m['free'] if v%3==0))
            m['fixed'][i],m['free'][j]=m['free'][j],m['fixed'][i]
        if case=='force':m['force_N'][0][0][0]+=1.
        if case=='permuted layout':m['sensors'].reverse();b['nodes']=m['sensors']
        if case=='subset':m['sensors']=m['sensors'][:8];b['nodes']=m['sensors']
        if case=='foreign':m['unapproved']=0
        b['model']=token(m)
        try:accept(m,b)
        except ValueError as exc:tests[case]=str(exc)
        check(tests.get(case)==why,(case,tests))
    return tests

def classify(r,d0):
    tau=1e-7+1.e-10*d0
    smallest=float(min(r))
    top=np.zeros(len(r),bool)
    best=(r<=smallest+tau)
    if d0<=smallest+tau:return False,np.zeros_like(best),top
    while top.sum()<3:
        left=np.flatnonzero(~top)
        if not len(left):break
        group=left[r[left]<=r[left].min()+tau]
        if len(group)+top.sum()>3:break
        top[group]=True
    return True,best,top

def run():
    before=pools()
    t=time.perf_counter()
    x,o=json.load(sys.stdin.buffer)
    read_ms=(time.perf_counter()-t)*1e3
    t=time.perf_counter()
    s=accept(x,o)
    denom=1-.8*s.rho
    bad=(denom<=1e-8)|(s.bres>1e-9)
    hi=np.divide(.8,denom,out=np.zeros_like(denom),where=~bad)
    # Uniform bound on equilibrium error, including floating-point cancellation
    # checked at both ends. The exact residual is affine in d/(1-rho*d).
    for i in range(336):
        if not bad[i] and s.update(i,.8)[1]:bad[i]=True
    zero=(s.norm*hi<=1.e-7)&~bad
    active=~(bad|zero)
    fact=np.zeros_like(s.T)
    fact[active]=s.T[active]/s.norm[active,None]**2
    scale=np.sqrt(2)*np.asarray(o['sigma_mm'])
    z0=np.array(o['baseline'])
    prep_ms=(time.perf_counter()-t)*1e3
    results=[];solves=0
    for current in o['current']:
        t=time.perf_counter()
        z=((np.array(current)-z0)/scale).ravel()
        d0=np.linalg.norm(z)
        a=np.clip(fact@z,0,hi)
        d_hat=a/(1+s.rho*a)
        residual=np.linalg.norm(z-s.T*a[:,None],axis=1)
        for i in np.flatnonzero(bad):
            def direct(d):
                nonlocal solves
                solves+=1
                delta=(s.direct(i,d)[s.pick]-s.u[s.pick])*1e3
                return np.linalg.norm(z-(delta/scale).ravel())
            ans=minimize_scalar(direct,bounds=(0,.8),method='bounded',options={'xatol':1.e-14})
            check(ans.success,'refactor')
            residual[i],d_hat[i]=min((ans.fun,ans.x),(d0,0.),(direct(.8),.8))
        alarm,best,top=classify(residual,d0)
        results.append((d0,residual,d_hat,alarm,best,top,1000*(time.perf_counter()-t)))
    data=dict(zip('d0 residual d_hat alarm best top ms'.split(),map(np.asarray,zip(*results))))
    tests=controls(x,o)
    # Synthetic tie and nonmonotone IDs are checked without knowledge of the states.
    assert not classify(np.ones(4),2.)[2].any()
    assert classify(np.array([.1,.2,.2,.2]),2.)[2].tolist()==[True,False,False,False]
    assert classify(np.array([.2,.1,.1,.4]),2.)[1].tolist()==[False,True,True,False]
    info=dict(read_ms=read_ms,prep_ms=prep_ms,threads_before=before,threads_after=pools(),opens=opens,
              peak_bytes=psutil.Process().memory_info().peak_wset,negative=tests,artificial_ties=3,
              direct_fallbacks=solves,templates=len(s.norm),states=len(results),candidate_checks=len(results)*336,
              min_den=float(denom.min()),max_basis_residual=float(s.bres.max()),near_zero=s.ids[zero].tolist())
    buf=io.BytesIO()
    np.savez(buf,**data,ids=s.ids,info=json.dumps(info))
    sys.stdout.buffer.write(buf.getvalue())
if __name__=='__main__':run()
