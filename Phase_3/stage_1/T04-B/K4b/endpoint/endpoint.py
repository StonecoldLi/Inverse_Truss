"""Numerical post-check only. Python 3.9 -I -B. Compute without labels, then compare."""
import csv,sys,io,os,hashlib,datetime,time,traceback,json
from pathlib import Path
start=time.perf_counter()
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[n]='1'
import numpy as np,mpmath as mp,scipy,psutil,threadpoolctl
from scipy.optimize import brentq
D=Path(__file__).resolve().parent
B=D.parents[1]
I=B/'revision/interval'
R=B.parent/'T04-B_Review'
root=B.parents[2]
assert (D.name,D.parent.name,B.name)==('endpoint','K4b','T04-B')
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
stage=sys.argv[1]
assert stage in ['compute','compare']
stamp=datetime.datetime.now().astimezone()
(D/'logs').mkdir(exist_ok=True)
prefix='logs/'+stamp.strftime('%Y%m%d_%H%M%S_%f_')+stage
pins={I/'intervals.csv':'504bda479014368109233e96f2a12a8e04581bba16f8ddc834cc2d9dad6590f8'}
if stage=='compare':
    pins.update({I/'summary.csv':'baf04092cf9b16c9183def45c1d97c45b2196f9acbc8656b08836914bcae6fd7',
                 B/'cases.csv':'7b8b62ba99e603228832f5691874f7adc26c693b849e2a62d0297751b04b5a9e',
                 R/'boundary_ci_comparison.csv':'6f6189c297057fe937b71b8975b8774d427002c129326b7dbdca14b96c5034d0',
                 R/'independent_audit.py':'0895f10b7975023ffb9abb7e60a0c26541afb548892f40296305eb135b702881'})
local={D/'plan.md',D/'endpoint.py'}
if stage=='compare':
    local.update(D/p for p in ('quantiles.csv','ties.csv','computed.json','certificate.json'))
allowed=set()
events=[]
def short(p):return os.path.relpath(p,D).replace('\\','/')
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if root not in p.parents:return
    write=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=p in allowed or (not write and (p in local or p in pins))
    events.append(dict(path=short(p),mode='w' if write else 'r',allowed=ok))
    if not ok:raise PermissionError(short(p))
sys.addaudithook(audit)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def put(name,b):
    p=D/name
    assert p.parent in (D,D/'logs')
    allowed.add(p)
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as fp:fp.write(b)
def save(name,x):put(name,(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode())
def table(name,x):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(x[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(x)
    put(name,f.getvalue().encode())
def key(r):return r['g'],r['row']
def src():return {k:sha(D/k) for k in ['endpoint.py','plan.md']}
def quantiles(params,n):
    # Integrate the quadratic interpolant over consecutive pairs of subintervals.
    a,b,h=params
    peak=min(b/a,.8/(1-.8*h))
    def logrel(d):
        c=d/(1-h*d)
        return (c-peak)*(b-.5*a*(c+peak))
    x=np.linspace(0,.8,n+1)
    y=np.exp(logrel(x))
    step=.8/n
    area=(y[:-1:2]+4*y[1::2]+y[2::2])*(step/3)
    acc=np.r_[0.,np.cumsum(area)]
    assert acc[-1]>0
    def Q(p):
        if p<=0:return 0.
        if p>=1:return .8
        mass=p*acc[-1]
        i=max(0,int(np.searchsorted(acc,mass,'left'))-1)
        j=i*2
        v,w,z=y[j:j+3]
        t=(mass-acc[i])/step
        # f(u) = v + c1*u + c2*u^2, u in [0,2].
        c2=(v-2*w+z)/2
        c1=w-v-c2
        def residual(u):return ((c2/3*u+c1/2)*u+v)*u-t
        r=2. if residual(2)<=0 else brentq(residual,0.,2.,xtol=1e-14)
        return min(.8,(j+r)*step)
    # Sign of derivative of Q(u+0.95)-Q(u) equals sign of log f(Q(u))-log f(Q(u+0.95)).
    def ends(u):return Q(u),Q(1. if u>=.05 else .95+u)
    def test(u):
        lo,hi=ends(u)
        return logrel(lo)-logrel(hi)
    if test(0.)>=0:u=0.
    elif test(.05)<=0:u=.05
    else:u=brentq(test,0.,.05,xtol=1e-15)
    lo,hi=ends(u)
    kkt=max(-test(u),0.) if u==0 else max(test(u),0.) if u==.05 else abs(test(u))
    return dict(lo=lo,hi=hi,u=u,log_left=logrel(lo),log_right=logrel(hi),kkt=kkt,et_lo=Q(.025),et_hi=Q(.975))
def lattice(params):
    a,b,h=params
    x=np.linspace(0,.8,4001)
    c=x/(1-h*x)
    mode=min(max(b/a,0.),c[-1])
    log=c*(b-.5*a*c)-mode*(b-.5*a*mode)
    pdf=np.exp(np.clip(log,-700,50))
    cdf=np.r_[0.,np.cumsum(.5*(pdf[:-1]+pdf[1:])*x[1])]
    cdf/=cdf[-1]
    j=np.searchsorted(cdf,cdf+.95)
    i=np.where(j<len(x))[0]
    assert np.array_equal(i,np.arange(len(i)))
    j=j[i]
    widths=x[j]-x[i]
    k=int(np.argmin(widths))
    steps=int((j-i).min())
    assert j[k]-i[k]==steps
    return x,cdf,i,j,steps,widths,k
def cert(coeff,numeric):
    # Direct high precision quadrature in d with decimal grid knots.
    mp.mp.dps=50
    a,b,h=[mp.mpf(v) for v in coeff]
    U=mp.mpf('0.8')
    mode=min(b/a,U/(1-U*h))
    def logrel(y):
        c=y/(1-h*y)
        return (c-mode)*(b-a*(c+mode)/2)
    def f(x):return mp.exp(logrel(x))
    total=mp.quad(f,[0,U])
    def mass(l,r):return mp.quad(f,[l,r])/total
    tail=mp.mpf('.05')
    L=mp.findroot(lambda t:mass(0,t)-tail, (mp.mpf('.61'),mp.mpf('.7')))
    probe=mass(L,U)
    gap=logrel(U)-logrel(L)
    assert gap>0 and abs(probe-mp.mpf('.95'))<mp.mpf('1e-40')
    assert abs(float(L)-numeric['lo'])<1e-11 and numeric['hi']==.8
    S=lambda v:mp.nstr(v,36)
    x,cdf,i,j,steps,widths,k=lattice(tuple(map(float,coeff)))
    ix=np.where(j-i==steps)[0]
    # Verify globally by scanning *all* 740- and 739-step windows.
    feasible=np.flatnonzero(cdf[steps:]-cdf[:-steps]>=.95)
    shorter=cdf[steps-1:]-cdf[:-(steps-1)]
    assert np.array_equal(i[ix],feasible) and max(shorter)<.95
    assert len(ix)==6 and steps==740 and len(set(widths[ix]))==1 and k==ix[0]
    result=[]
    for t in ix:
        l,r=map(int,(i[t],j[t]))
        lo,hi=mp.mpf(l)/5000,mp.mpf(r)/5000
        result.append(dict(left_index=l,right_index=r,steps=r-l,grid_lo=S(lo),grid_hi=S(hi),
            float_width_hex=widths[t].hex(),argmin_selected=int(t==k),mass_trapezoid=float(cdf[r]-cdf[l]),
            mass_direct=S(mass(lo,hi)),right_touches_support=int(hi==U),
            log_left=S(logrel(lo)),log_right=S(logrel(hi)),log_right_minus_left=S(logrel(hi)-logrel(lo)),
            excluded_upper_exceeds_left=int(hi<U and logrel(U)>logrel(lo)),log_upper_minus_left=S(logrel(U)-logrel(lo))))
    table('ties.csv',result)
    out=dict(g='48',row='30',member='282',coeff=coeff,dps=mp.mp.dps,min_steps=steps,
        max_mass_one_step_shorter=float(max(shorter)),grid_ties=len(ix),argmin_zero_based=k,
        float_ties=int(sum(widths==widths[k])),support_upper=S(U),continuous_lo=S(L),continuous_hi=S(U),
        mass_direct=S(probe),log_left=S(logrel(L)),log_right=S(logrel(U)),log_right_minus_left=S(gap),
        numeric_endpoint_error=abs(float(L)-numeric['lo']))
    save('certificate.json',out)
    return out

def compute():
    out=[]
    cert_info=None
    for r in rows(I/'intervals.csv'):
        coeff=[r[k] for k in ('a','b','rho')]
        params=tuple(map(float,coeff))
        assert params[0]>0 and params[1]>0 and .8*params[2]<1
        q=quantiles(params,65536)
        c=quantiles(params,32768)
        delta=max(abs(q[a]-c[a]) for a in ('lo','hi','et_lo','et_hi'))
        x,_,i,j,_,w,k=lattice(params)
        out.append(dict(g=r['g'],row=r['row'],first=r['first'],**q,convergence=delta,
            grid_lo=float(x[i[k]]),grid_hi=float(x[j[k]])))
        if key(r)==('48','30'):
            assert r['first']=='282'
            cert_info=cert(coeff,q)
    assert len(out)==len(set(key(r) for r in out))==1200 and cert_info
    checks=dict(n=len(out),ties=cert_info['grid_ties'],max_kkt=max(r['kkt'] for r in out),
         max_convergence=max(r['convergence'] for r in out))
    assert checks['max_kkt']<1e-8 and checks['max_convergence']<1e-8,checks
    table('quantiles.csv',out)
    save('computed.json',dict(source=src(),checks=checks,outputs={p:sha(D/p) for p in ['ties.csv','certificate.json','quantiles.csv']}))
    return checks
def compare():
    previous=json.loads((D/'computed.json').read_bytes())
    assert previous['source']==src()
    for p,h in previous['outputs'].items():assert sha(D/p)==h
    result={key(r):r for r in rows(D/'quantiles.csv')}
    frozen={key(r):r for r in rows(I/'intervals.csv')}
    peer={key(r):r for r in rows(R/'boundary_ci_comparison.csv')}
    cases={key(r):r for r in rows(B/'cases.csv') if r['condition']=='geo10'}
    assert result.keys()==frozen.keys()==cases.keys() and len(peer)==59
    assert set(peer)=={k for k,t in cases.items() if t['hit']=='1'}
    amax=gmax=0.
    details=[]
    for k,r in result.items():
        t=cases[k]
        assert r['first']==t['first']==frozen[k]['first']
        amax=max(amax,*[abs(float(frozen[k][z])-float(r[q])) for z,q in
                        [('hpd_lo','lo'),('hpd_hi','hi'),('et_lo','et_lo'),('et_hi','et_hi')]])
        if k not in peer:continue
        z=peer[k]
        assert z['member']==r['first']==t['member'] and float(z['truth_d'])==float(t['d'])
        gmax=max(gmax,*[abs(float(z['hpd_'+a])-float(r['grid_'+a])) for a in ('lo','hi')])
        line=dict(g=k[0],row=k[1],member=z['member'],tier=z['tier'],d=t['d'])
        for method,pref in [('grid','grid_'),('et','et_'),('continuous','')]:
            lo,hi=[float(r[pref+s]) for s in ['lo','hi']]
            line[method+'_covered']=int(lo<=float(t['d'])<=hi)
            line[method+'_width']=hi-lo
        assert line['et_covered']==int(t['covered']) and line['grid_covered']==int(z['hpd_cov'])
        details.append(line)
    changes=[key(r) for r in details if r['continuous_covered']!=r['grid_covered']]
    assert changes==[('48','30')] and amax<1.e-9 and gmax<1.e-12,(changes,amax,gmax)
    summary=[]
    ref={(r['tier'],r['approach']):r for r in rows(I/'summary.csv')}
    for tier in ('d10','d25','d50','d80'):
        sub=[s for s in details if s['tier']==tier]
        n=sum(r['scope'] in ('primary','strong') and 'd'+str(round(100*float(r['d'])))==tier for r in cases.values())
        assert n==180
        for method in ('et','grid','continuous'):
            y=sum(r[method+'_covered'] for r in sub)
            w=sum(r[method+'_width'] for r in sub)/len(sub)
            if method!='grid':
                a=ref[tier,'et_first' if method=='et' else 'hpd_first']
                assert int(a['covered'])==y and int(a['valid'])==len(sub) and abs(float(a['width'])-w)<1e-9
            summary.append(dict(tier=tier,method=method,covered=y,valid=len(sub),n=n,conditional=y/len(sub),e2e=y/n,conditional_width=w))
    table('by_case.csv',details)
    table('coverage.csv',summary)
    summary_stats=dict(cases=len(result),correct=len(details),grid_change_keys=changes,grid_max_error=gmax,
       et_and_continuous_max_error=amax,internal_changes=0,failed=0)
    save('comparison.json',summary_stats)
    return summary_stats
status='interrupted'
try:
    for p,h in pins.items():assert sha(p)==h,p
    pools=threadpoolctl.threadpool_info()
    assert all(x['num_threads']==1 for x in pools)
    stats=compute() if stage=='compute' else compare()
    print(stage,stats)
    status='ok'
except BaseException:
    status=traceback.format_exc()
    raise
finally:
    log=dict(start=stamp.isoformat(),job=stage,python=sys.version,exe=sys.executable,
        numpy=np.__version__,scipy=scipy.__version__,mpmath=mp.__version__,
        source=src(),seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset,
        status=status,threads=threadpoolctl.threadpool_info(),inputs={short(p):h for p,h in pins.items()},
        blocked=sum(not e['allowed'] for e in events),opens=events.copy())
    save(prefix+'.json',log)
