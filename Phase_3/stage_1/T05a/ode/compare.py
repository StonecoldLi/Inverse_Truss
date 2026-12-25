"""T05a: full-span extensible elastica shot independently from the force and geometry table."""
import os
for x in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[x]='1'
import csv,datetime as dt,hashlib,io,itertools,json,math,sys,time,traceback
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import solve_ivp
import psutil,threadpoolctl

O=Path(__file__).resolve().parent
T=O.parent
ROOT=T.parents[2]
SRC=T/'source/specimens.csv'
assert sys.dont_write_bytecode and sys.flags.isolated and __debug__
assert O.name=='ode' and T.name=='T05a' and T.parent.name=='stage_1'
assert Path.cwd().resolve()==T
sys_args=sys.argv[1:] or ['pilot','check-pilot','expanded','check-expanded']
assert set(sys_args)<=set(['pilot','check-pilot','expanded','check-expanded'])
phases={'pilot':[0.,.001,-.001,.002,-.002], 'expanded':[.005,-.005,.01,-.01,.02,-.02]}
actual=('C06','C11','WX','WmX')
ctrl=('C05','T05','C15','T15','C30','T30')
keys=('member','d','ratio','load')
channels=('dx_mm','dy_mm','plus_ue','minus_ue')
source={'compare.py', 'plan.md'}
logpath=O/'logs'
logpath.mkdir(exist_ok=True)
opened=[]
allowed={O/s for s in source}|{SRC}
targets=set()

def rel(p):
    return os.path.relpath(p,O).replace('\\','/')
def audit(evt,args):
    if evt!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if ROOT not in p.parents:return
    writing=bool(args[2]&(os.O_CREAT|os.O_TRUNC|os.O_APPEND|os.O_RDWR|os.O_WRONLY))
    ok=p in targets or (not writing and p in allowed)
    opened.append([rel(p),'w' if writing else 'r',int(ok)])
    if not ok:raise PermissionError(rel(p))
sys.addaudithook(audit)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,b):
    assert p.parent in (O,logpath) and not p.is_symlink()
    targets.add(p)
    if p.exists():assert p.read_bytes()==b,rel(p)
    else:
        with p.open('xb') as f:f.write(b)
def save(p,d):
    put(p,(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def table(p,q):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(q[0]),lineterminator='\n')
    w.writeheader(); w.writerows(q)
    put(p,s.getvalue().encode())
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def key(r):
    return r['member'],float(r['d']),float(r['ratio']),r['load']
def uniq(q):
    a={key(r):r for r in q}
    assert len(a)==len(q)
    return a
def size(q):
    return float(np.max(np.abs(q)))
def section(sp):
    L,D,t,E=[float(sp[z]) for z in ('L','D','t','E')]
    assert L>.1 and D>2*t>0 and E>0
    area=math.pi*t*(D-t)
    inertia=area*(D*D+(D-2*t)**2)/16
    pcr=math.pi**2*E*inertia/L**2
    return L,D,E*area,pcr

def shoot(sp,d,e,N,refine):
    # r=X/L, p=theta_0', a=T/EA, b=T L^2/EI. Positive T stretches the specimen.
    L,D,EA,P=section(sp)
    a=N/(EA*(1-d))
    beta=N/(P*(1-d))
    assert beta.min()>=-.45 and size(a)<.01
    b=np.pi**2*beta
    lam=1+a
    h=np.pi*e
    th0=np.arctan(h)
    ileft=th0/(1+lam*beta)
    zero=np.zeros_like(e)
    one=zero+1.
    def fun(r,Z):
        th,y,dx,H,S,j,w=Z.reshape(7,-1)
        u=np.pi*r
        q=h*math.cos(u)
        g=np.sqrt(1+q*q)
        p=-math.pi*math.sin(u)*h/(1+q*q)
        s,c=np.sin(th),np.cos(th)
        lamg=(1+a*c)*g
        return np.stack((p+b*g*y,lamg*s,lamg*c-1,a*c*g,g,b*g*w,(lamg*c-a*g*s*s)*j)).ravel()
    samples=np.array([0.,.125,.25,.375,.5-.05/L,.5,.5+.05/L,.625,.75,.875,1.])
    assert (np.diff(samples)>0).all()
    nfev=0
    for k in range(1,9):
        start=np.stack((ileft,zero,zero,zero,zero,one,zero)).ravel()
        solution=solve_ivp(fun,(0.,1.),start,method='DOP853',t_eval=samples,
                           max_step=1/(48 if refine else 24),
                           rtol=2.e-13 if refine else 5.e-12,atol=5.e-16 if refine else 3.e-14)
        nfev+=solution.nfev
        assert solution.success,solution.message
        Z=solution.y.reshape(7,-1,len(samples))
        assert np.isfinite(Z).all()
        th,y,dx,H,S,j,w=Z
        slope=w[:,-1]
        assert slope.min()>.2
        if size(y[:,-1])<2.e-14:break
        ileft=ileft-y[:,-1]/slope
    else:raise RuntimeError('Full-span shooting did not close')
    mA,mB=4,6
    a0=np.arctan(h*np.cos(np.pi*samples[mA]))
    b0=np.arctan(h*np.cos(np.pi*samples[mB]))
    def diff(x):return x[:,mB]-x[:,mA]
    R=D/(2*L)
    def side(z):
        length=diff(S)-z*(b0-a0)
        assert length.min()>0
        return length*L*1000,1e6*(diff(H)-z*(diff(th)-(b0-a0)))/length
    lp,plus=side(R); lm,minus=side(-R)
    summary=dict(dx_mm=1.e3*L*dx[:,-1],dy_mm=1.e3*L*(y[:,5]-e),plus_ue=plus,minus_ue=minus,
                 mean_ue=(plus+minus)*.5,difference_ue=plus-minus,
                 initial_plus_mm=lp,initial_minus_mm=lm,theta_start=th[:,0],
                 end_y_over_L=y[:,-1],end_moment_Nm=N*y[:,-1]*L,
                 mid_angle_rad=th[:,5],end_sensitivity=slope)
    stats=dict(max_iter=k,nfev=nfev,min_jac=float(slope.min()),
               final_closure=size(y[:,-1]),mid_angle=size(th[:,5]),
               symmetry_y_mm=1e3*L*size(y-y[:,::-1]),symmetry_theta=size(th+th[:,::-1]))
    assert stats['final_closure']<1e-11 and stats['mid_angle']<1e-10
    assert stats['symmetry_y_mm']<1e-7 and stats['symmetry_theta']<1e-10
    return summary,Z,stats

def prescribed(sp,phase):
    L,D,EA,P=section(sp)
    load={z:float(sp['N_'+z]) for z in actual}
    load.update({z:P*(1 if z[0]=='T' else -1)*int(z[1:])/100. for z in ctrl})
    return [dict(member=sp['member'],d=d,ratio=e,load=z,N=N)
            for d,e,(z,N) in itertools.product((0.,.1,.25),phases[phase],load.items())]
def vectors(rows):
    return tuple(np.asarray([r[n] for r in rows]) for n in ('d','ratio','N'))

def limits(sp):
    L,D,EA,P=section(sp)
    # Straight member, exact zero load, and limiting amplification as the initial bow vanishes.
    test=[dict(d=d,ratio=e,N=N) for d,e,N in
          itertools.product((0.,.1,.25),(0.,1.e-7,-1.e-7),(-.3*P,0.,.3*P))]
    test+=[dict(d=0.,ratio=e,N=0.) for e in phases['pilot'][1:]]
    d,e,N=vectors(test)
    x,Z,stats=shoot(sp,d,e,N,True)
    a=N/(EA*(1-d))
    q=1+a
    mid=q/(1+q*N/((1-d)*P))
    m=e!=0
    amp=size(1+x['dy_mm'][m]/(1.e3*L*e[m])-mid[m])
    m=e==0
    errx=size(x['dx_mm'][m]-L*a[m]*1.e3)
    erry=size(x['dy_mm'][m])
    erru=max(size(x[c][m]-a[m]*1.e6) for c in ('plus_ue','minus_ue'))
    m=N==0
    zero_mm=max(size(x[c][m]) for c in channels[:2])
    zero_ue=max(size(x[c][m]) for c in channels[2:])
    assert max(errx,erry,zero_mm)<1.e-7 and max(erru,zero_ue)<1.e-4 and amp<1.e-7
    return dict(n=len(test),straight_dx_error_mm=errx,straight_dy_error_mm=erry,
                straight_strain_error_ue=erru,zero_mm=zero_mm,zero_ue=zero_ue,
                small_deflection_factor_error=amp)

def batch(sp,phase):
    L,D,EA,P=section(sp)
    rows=prescribed(sp,phase)
    d,e,N=vectors(rows)
    a,Z1,s1=shoot(sp,d,e,N,False)
    b,Z2,s2=shoot(sp,d,e,N,True)
    ref_mm=np.max(np.abs(Z1[1:3]-Z2[1:3]),axis=(0,2))*L*1.e3
    ref_ue=np.maximum(np.abs(a['plus_ue']-b['plus_ue']),np.abs(a['minus_ue']-b['minus_ue']))
    assert size(ref_mm)<1.e-7 and size(ref_ue)<1.e-4
    for i,r in enumerate(rows):
        r.update({c:float(x[i]) for c,x in b.items()})
        r.update(max_refine_mm=float(ref_mm[i]),max_refine_ue=float(ref_ue[i]))
    mapped=uniq(rows)
    mirror=[]
    for (name,loss,ratio,force),r in mapped.items():
        if ratio<=0:continue
        p=mapped[name,loss,-ratio,force]
        mirror.append([r['dx_mm']-p['dx_mm'],r['dy_mm']+p['dy_mm'],
                       r['plus_ue']-p['minus_ue'],r['minus_ue']-p['plus_ue']])
    assert size(mirror)<1e-7
    stats=dict(n=len(rows),base=s1,refined=s2,max_refine_mm=size(ref_mm),max_refine_ue=size(ref_ue),
               sign_pairs=len(mirror),sign_mm=size(np.array(mirror)[:,:2]),sign_ue=size(np.array(mirror)[:,2:]))
    if phase=='pilot':stats['limits']=limits(sp)
    return rows,stats

def compare(x,p):
    ref,beam=uniq(read(x)),uniq(read(p))
    assert set(beam)==set(ref)
    out=[]
    sig=dict(dx_mm=.02,dy_mm=.05,plus_ue=5.,minus_ue=5.,mean_ue=5/math.sqrt(2),difference_ue=5*math.sqrt(2))
    for k,r in ref.items():
        y=beam[k]
        nerr=abs(float(y['N'])-float(r['N']))
        assert nerr<1.e-7
        z={c:r[c] for c in keys}
        z.update(N=float(r['N']),force_error_N=nerr)
        solution={c:float(y[c]) for c in channels}
        solution.update(mean_ue=(solution['plus_ue']+solution['minus_ue'])/2,
                        difference_ue=solution['plus_ue']-solution['minus_ue'])
        for c,v in solution.items():
            ode=float(r[c])
            err=v-ode
            z['beam_'+c]=v
            z['delta_'+c]=err
            z['rel_'+c]=abs(err/ode) if abs(ode)>sig[c] else ''
            z['ok_'+c]=int(abs(err)<sig[c]*.1 and (abs(ode)<=sig[c] or abs(err/ode)<.01))
        out.append(z)
    def grouped(rows,c):
        a=max(rows,key=lambda r:abs(r['delta_'+c]))
        active=[r for r in rows if r['rel_'+c]!='']
        worst=max(active,key=lambda r:r['rel_'+c]) if active else None
        return dict(ok=sum(r['ok_'+c] for r in rows),n=len(rows),absolute_max=abs(a['delta_'+c]),
                    absolute_key=key(a),relative_n=len(active),relative_max=worst['rel_'+c] if active else None,
                    relative_key=key(worst) if active else None)
    summary={}
    for g,names in {'actual':actual,'controlled':ctrl}.items():
        rows=[r for r in out if r['load'] in names]
        summary[g]={c:grouped(rows,c) for c in sig}
    return out,dict(n=len(out),force_err_N=max(r['force_error_N'] for r in out),groups=summary,
                    failed=[key(r) for r in out if not all(r['ok_'+c] for c in sig)])

def task(job):
    ischeck=job.startswith('check-')
    phase=job.split('-')[-1]
    files=[SRC,O/'plan.md',O/'compare.py']
    ode=O/(phase+'_ode.csv')
    data=T/(phase+'.csv')
    answer=O/(phase+'_deltas.csv')
    meta=O/(phase+('_errors.json' if ischeck else '_ode.json'))
    output=[answer if ischeck else ode,meta]
    if ischeck:files.extend([data,ode,O/(phase+'_ode.json')])
    if phase=='expanded':files.append(O/'pilot_ode.json')
    allowed.clear()
    allowed.update(files)
    targets.clear()
    opened.clear()
    now=dt.datetime.now().astimezone()
    prefix=now.strftime('%Y%m%d_%H%M%S_%f_')+job
    log=logpath/(prefix+'.json')
    src_copy=logpath/(prefix+'.txt')
    seconds=time.perf_counter()
    cpu=time.process_time()
    rec=dict(job=job,began=now.isoformat(),argv=[sys.executable,'-I','-B']+sys.argv,
             python=sys.version,numpy=np.__version__,scipy=scipy.__version__,threads_start=threadpoolctl.threadpool_info(),
             hardware=os.environ.get('PROCESSOR_IDENTIFIER'),ok=False)
    try:
        assert all(v['num_threads']==1 for v in rec['threads_start'])
        rec['inputs']={rel(p):sha(p) for p in files}
        assert sha(SRC)=='c49840eb958bdb1db87a4a791e84256ce79f9067c19691fa74bc561449436aa1'
        if ischeck:
            with (O/(phase+'_ode.json')).open(encoding='utf8') as f:assert json.load(f)['table']==sha(ode)
            rows,status=compare(ode,data)
            table(answer,rows)
            save(meta,dict(checks=status,table=sha(answer),inputs=rec['inputs']))
            print(job,'keys',len(rows),'failed',len(status['failed']))
            assert not status['failed'],status['failed'][:5]
        else:
            specs=read(SRC)
            assert len(specs)==len({s['member'] for s in specs})==4
            rows,all_stats=[],{}
            for sp in specs:
                q,stat=batch(sp,phase)
                rows.extend(q)
                all_stats[sp['member']]=stat
            assert len(uniq(rows))==len(specs)*len(phases[phase])*3*10
            table(ode,rows)
            save(meta,dict(n=len(rows),checks=all_stats,table=sha(ode),inputs=rec['inputs']))
            print(job,'n',len(rows),'refine mm',max(r['max_refine_mm'] for r in rows),
                  'refine ue',max(r['max_refine_ue'] for r in rows))
        assert all(sha(p)==rec['inputs'][rel(p)] for p in files)
        rec['outputs']={rel(p):sha(p) for p in output}
        rec['threads_end']=threadpoolctl.threadpool_info()
        assert all(v['num_threads']==1 for v in rec['threads_end'])
        assert all(ev[-1] for ev in opened)
        rec['ok']=True
    except BaseException:
        rec['error']=traceback.format_exc()
        put(src_copy,(O/'compare.py').read_bytes())
        raise
    finally:
        rec.update(seconds=time.perf_counter()-seconds,cpu=time.process_time()-cpu,opens=list(opened),
                   blocked=sum(not ev[-1] for ev in opened),peak_bytes=psutil.Process().memory_info().peak_wset)
        save(log,rec)
        print(rel(log))
for job in sys_args:task(job)
