"""Shooting check of the four already identified members. No original solver is imported."""
from pathlib import Path
import sys,time,os,json,csv,hashlib,io,datetime,traceback,math,itertools
for k in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS'.split(): os.environ[k]='1'
import numpy as np, scipy, threadpoolctl, psutil
from scipy.integrate import solve_ivp

R=Path(__file__).resolve().parent
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode and len(sys.argv)==1
assert R.name=='ode_check' and R.parent.name=='local_check' and R.parents[1].name=='T05a'
stamp=datetime.datetime.now().astimezone()
log=R/'logs'/stamp.strftime('%Y%m%d_%H%M%S_%f')
log.mkdir(parents=True,exist_ok=False)
start=time.perf_counter()
files={
  R.parent/'config.json':'3E94E79218323B1E3710C5E78933E90B1141A6891CE458AF695DF1A115E0D146',
  R.parent/'split.csv':'EE4D26040BAC80294B14DA005052C07E62DA8619CF823130F6D9A3F231E2690D',
  R.parents[1]/'source/specimens.csv':'C49840EB958BDB1DB87A4A791E84256CE79F9067C19691FA74BC561449436AA1',
  R.parent/'states.csv':'2B262E6A0555057036B54DC5DE81D040EAC3DF80279A34B6C457FEC0DCDFC96D'}
events=[]
def guard(event,a):
    if event!='open' or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(R.parents[4]):return
    w=bool(a[2]&(os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_RDWR|os.O_APPEND))
    ok=(not w and p in files) or p.is_relative_to(R)
    events.append(dict(path=p.relative_to(R.parents[4]).as_posix(),mode='w' if w else 'r',allowed=int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,b):
    assert p.is_relative_to(R) and p.resolve()==p
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
def dump(p,a):save(p,(json.dumps(a,indent=2,allow_nan=False)+'\n').encode())
def table(p,t):
    buf=io.StringIO(newline='')
    wr=csv.DictWriter(buf,fieldnames=t[0].keys())
    wr.writeheader()
    wr.writerows(t)
    save(p,buf.getvalue().encode())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def threads():
    libs=threadpoolctl.threadpool_info()
    assert libs and all(h['num_threads']==1 for h in libs)
    return libs
def peak(v):return float(np.max(abs(v)))

def shoot(spec,s,opts,dxmax):
    L=math.dist([float(spec[k+'1']) for k in 'xyz'],[float(spec[k+'2']) for k in 'xyz'])
    D,t,E0,nu=map(float,[spec[k] for k in ['D','t','E','nu']])
    A=math.pi*(D-t)*t
    I=math.pi/64*(D**4-(D-2*t)**4)
    assert abs(float(s['length_m'])-L)<1e-12 and abs(float(s['gauge_start_m'])-L/2+.05)<1e-12
    assert abs(float(s['gauge_end_m'])-L/2-.05)<1.e-12
    low=L/2-.05
    m=1-2*t/D
    kc=6*(1+nu)*(1+m*m)**2/((7+6*nu)*(1+m*m)**2+(20+12*nu)*m*m)
    ks={.114:.5011,.159:.50128}[D]
    N0=np.array([float(spec['N_'+key[1]]) for key in opts])
    factor=np.array([key[4] for key in opts])
    alpha=np.array([key[3] for key in opts])
    d=np.array([key[5] for key in opts])
    r=np.array([key[6] for key in opts])
    kappa=np.array([kc if key[7]=='cowper' else ks for key in opts])
    K=np.array([float(s['env']) if key[2]=='coupled' else 0. for key in opts])
    load=N0*factor*(1+K*L/(E0*A))
    EA=E0*A*(1-d)
    KR=alpha*E0*I/L
    B=alpha/(1-d)
    Q=A*L*L/I
    chi=1-2*(1+nu)/kappa
    scale=K*L/EA
    # Guess from a straight spring, never from reference predictions.
    f=load/(EA+K*L)
    a=np.zeros_like(f)
    nev=0
    for it in range(8):
        # v = incremental angle, y and x = current ordinate and chord extension, scaled by L.
        # Derivatives in rows 3..8 carry sensitivity to the two shooting variables a and f.
        def rhs(z,state):
            v,y,x,va,ya,xa,vf,yf,xf,length,stretch=state.reshape(11,-1)
            slope=r*(np.pi*math.cos(np.pi*z))
            jac=np.sqrt(1+slope*slope)
            sv=np.sin(v);cv=np.cos(v)
            sn=(sv+slope*cv)/jac;cs=(cv-slope*sv)/jac
            V=jac*(B*a+Q*f*y)
            Y=jac*sn*(1+chi*f*cs)
            # Evaluate the increment directly, avoiding subtraction of chord lengths.
            xp=jac*(1-chi*sn*sn)
            X=-2*np.sin(v/2)**2-slope*sv+f*xp
            dy=jac*(cs+chi*f*(cs*cs-sn*sn))
            dx=-jac*sn*(1+2*chi*f*cs)
            return np.array([V,Y,X,jac*(B+Q*f*ya),dy*va,dx*va,
                jac*Q*(y+f*yf),dy*vf+jac*sn*cs*chi,dx*vf+xp,jac,jac*f*cs]).ravel()
        init=np.zeros((11,len(a)))
        init[0]=a;init[3]=1
        def ode(l,r,init):
            nonlocal nev
            z=solve_ivp(rhs,(l,r),init.ravel(),method='DOP853',max_step=dxmax,
                        atol=2.e-14,rtol=2.e-12,t_eval=[r])
            nev+=z.nfev
            assert z.success and np.isfinite(z.y).all()
            return z.y[:,-1].reshape(11,-1)
        left=ode(0.,low/L,init)
        left[-2:]=0.
        end=ode(low/L,.5,left)
        v,y,x,va,ya,xa,vf,yf,xf,length,stretch=end
        residual=f+2*scale*x-load/EA
        if peak(v)<4.e-15 and peak(residual)<4.e-16:break
        a21=2*scale*xa
        a22=1+2*scale*xf
        det=va*a22-vf*a21
        assert np.min(abs(det))>1.e-3
        a-=(a22*v-vf*residual)/det
        f-=(va*residual-a21*v)/det
    else:raise ArithmeticError('unconverged')
    # Same material gauge. Reference lengths differ by the initial turning angle.
    g=length*2*L
    turn0=-2*np.arctan(np.pi*r*math.cos(math.pi*low/L))
    inc=2*(v-left[0])
    p=1e6*(2*L*stretch-D/2*inc)/(g-D/2*turn0)
    n=1e6*(2*L*stretch+D/2*inc)/(g+D/2*turn0)
    out=dict(reaction_N=EA*f,dx_mm=2000*L*x,dy_mm=1000*L*(y-r),mid_mm=1000*L*y,
        plus_ue=p,minus_ue=n,mean_ue=(p+n)*.5,diff_ue=p-n,
        center_ue=1.e6*stretch/length,flex_ue=-1.e6*D/2*inc/g,rot_A=a,M_A=KR*a)
    diag=dict(max_mid_rotation=peak(v),max_force_residual_N=peak(residual*EA),passes=it+1,evaluations=nev)
    return out,diag

def main():
    for p,digest in files.items():
        if p.name!='states.csv':assert p.resolve()==p and sha(p).upper()==digest
    cfg=json.loads((R.parent/'config.json').read_bytes())
    spec={int(v['member']):v for v in rows(R.parents[1]/'source/specimens.csv')}
    split={int(v['member']):v for v in rows(R.parent/'split.csv')}
    assert list(split)==list(spec)==cfg['members']
    assert cfg['gauge_m']==.1
    data=[];diagnostics=[]
    names='member load scheme alpha factor d abs_bow shear'.split()
    for m in cfg['members']:
        assert spec[m]['tag']==split[m]['graph']=='dev_C2_S1_01'
        opts=[(m,ld,'fixed',0,1.,d,b,sh) for ld,d,b,sh in itertools.product(cfg['loads'],cfg['d'],cfg['abs_bow'],('section','cowper'))]
        opts+=[(m,ld,'coupled',a,t,d,b,sh) for ld,a,t,d,b,sh in itertools.product(cfg['loads'],cfg['alpha'],cfg['scales'],cfg['d'],cfg['abs_bow'],('section','cowper'))]
        outputs=[]
        for step in [.04,.02]:
            results,diag=shoot(spec[m],split[m],opts,step)
            diagnostics.append(dict(member=m,count=len(opts),max_step=step,**diag))
            outputs.append(results)
        for i,key in enumerate(opts):
            row=dict(zip(names,key))
            row.update({k:val[i] for k,val in outputs[1].items()})
            row.update({k+'_refine':abs(val[i]-outputs[0][k][i]) for k,val in outputs[1].items()})
            data.append(row)
        print(m,diagnostics[-1],flush=True)
    assert len(data)==9216
    table(R/'computed.csv',data)
    stage['before_reference']=sha(R/'computed.csv')
    ref=R.parent/'states.csv'
    assert ref.resolve()==ref and sha(ref).upper()==files[ref]
    def key(r):return tuple(t(r[k]) for k,t in zip(names,[int,str,str,int,float,float,float,str]))
    refs=rows(ref)
    ix={key(v):v for v in refs}
    assert len(ix)==len(refs)==len(data) and set(map(key,data))==set(ix)
    assert all(v['valid']=='1' for v in refs)
    checks=[];fail=[]
    for case in ['all','fixed','coupled']:
        sub=[v for v in data if case=='all' or v['scheme']==case]
        for k in outputs[0]:
            lim=1e-4 if k=='reaction_N' else 1.e-5 if k=='M_A' else 1.e-10 if k=='rot_A' else 1.e-7 if k.endswith('_mm') else 1.e-5
            vals=[abs(v[k]-float(ix[key(v)][k])) for v in sub]
            diff=[v[k+'_refine'] for v in sub]
            record=dict(scope=case,quantity=k,n=len(vals),limit=lim,reference_max=max(vals),refinement_max=max(diff),
                        worst_key='|'.join(map(str,key(sub[int(np.argmax(vals))]))),passed=sum(int(a<lim and b<lim) for a,b in zip(vals,diff)))
            checks.append(record)
            if case=='all':
                for v,a,b in zip(sub,vals,diff):
                    if not (a<lim and b<lim):
                        fail.append(dict(key='|'.join(map(str,key(v))),quantity=k,ref_delta=a,step_delta=b))
    table(R/'checks.csv',checks)
    table(R/'diagnostics.csv',diagnostics)
    if fail:table(log/'failures.csv',fail)
    assert not fail,fail[:2]
    summary=dict(states=len(data),fixed=sum(1 for v in data if v['scheme']=='fixed'),quantities=len(outputs[1]),failed=len(fail),
             inputs={str(p.relative_to(R.parents[1])):d for p,d in files.items()},prediction_sha=stage['before_reference'],
             max_reference={w:max(a['reference_max'] for a in checks if a['quantity'].endswith(w)) for w in ['_ue','_mm','_N','M_A','rot_A']})
    dump(R/'results.json',summary)
    print(summary['max_reference'])

stage=dict(when=stamp.isoformat(),command=[sys.executable,'-I','-B',*sys.argv],code=sha(Path(__file__)),
          python=sys.version,numpy=np.__version__,scipy=scipy.__version__,threads=threads())
try:
    main()
    p=[dict(file=f.name,bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(R.iterdir()) if f.is_file() and f.name!='manifest.csv']
    table(R/'manifest.csv',p)
    stage.update(ok=True,manifest=sha(R/'manifest.csv'))
except BaseException:
    stage.update(ok=False,error=traceback.format_exc())
    raise
finally:
    stage.update(peak_MiB=psutil.Process().memory_info().peak_wset/2**20,seconds=time.perf_counter()-start,
                 threads_after=threads(),blocked=sum(not r['allowed'] for r in events))
    table(log/'access.csv',events[:])
    stage['access_sha256']=sha(log/'access.csv')
    dump(log/'session.json',stage)
    print(log.name,stage['seconds'],stage['peak_MiB'])
