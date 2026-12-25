"""S3-02 conditional cylinder relaxation, only nominal data. Recompute read-only by default."""
import os
for name in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import csv, io, math, json, time, sys, platform, hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri
import scipy, psutil, threadpoolctl

W=Path(__file__).resolve().parent
BASE=W.parents[3]
F=BASE/'Phase_3/stage_2/S2-06/work/family'
OUT=W/'bounds'
BUILD=sys.argv[1:]==['--build']
PRICES={'z_55':.01009938084,'xyz_35':.00976476289,'xyz_all':.00965463468}
SIGMA=.00125
CAP=12.
BUDGET=1.5
RHO_UP=2.**-34
CDF_EPS=2.e-9
ARITH=1.e-8
GAP=2.e-7
GRID=2**15
sources=[]
outputs={}
def need(cond,msg):
    if not cond:
        raise ValueError(msg)
def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
        return h.hexdigest()
def track(p,keys):
    sources.append(dict(path=p.relative_to(BASE).as_posix(),fields=keys,role='nominal bound, read only',
                        sha256=digest(p),bytes=p.stat().st_size,at=datetime.now().astimezone().isoformat(timespec='seconds')))
    return p
def checkfile(name,buf):
    p=W/name
    if BUILD and not p.exists():
        with p.open('xb') as f:f.write(buf)
    need(p.read_bytes()==buf, 'artifact mismatch '+name)
    outputs[name]=digest(p)
def csvbytes(rows):
    dst=io.StringIO(newline='')
    wr=csv.DictWriter(dst,fieldnames=rows[0],lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
    return dst.getvalue().encode('utf-8-sig')
def peak():
    a=psutil.Process().memory_info().peak_wset
    need(a<4*1024**3,'over 4 GiB')
    return a
def pools():
    np.eye(3)@np.eye(3)
    x=threadpoolctl.threadpool_info()
    need(x and all(i['num_threads']==1 for i in x),'thread count')
    return x
def assemble():
    """Use only two-load operators explicitly identified in family/compute.py L29-42."""
    for p,loc in [
        (W/'plan.md','bound scope'),(W/'bound.py','this implementation'),
        (BASE/'Phase_3/stage_3/astra_phase3_stage3_todo_v1.0_20261225.md','L167-170'),
        (BASE/'Phase_3/stage_3/S3-01/key/decision.md','L136'),
        (BASE/'Phase_3/stage_3/前期思考/ver_1/网架损伤反演_文献对照与创新建议.md','L194-213'),
        (BASE/'Phase_3/stage_3/前期思考/ver_2/verification_experiments.py','L88-118, source text only'),
        (F/'README.md','scope'),(F/'compute.py','L29-42, source text only')]:
        track(p,loc)
    reg=track(BASE/'Phase_3/stage_3/S3-01/work/split.csv','g=25..34,role,family,fold,members,free_z,p_Z55,p_XYZ35')
    roster={int(r['g']):r for r in csv.DictReader(reg.read_text(encoding='utf-8-sig').splitlines())}
    with np.load(track(F/'distances.npz','g=25..34 only, g,rod,d,w,D,layouts'),allow_pickle=False)as src:
        mask=src['g']<35
        historical={k:src[k][mask] for k in ('g','rod','d','w','D')}
        cols=[src['layouts'].tolist().index(k) for k in PRICES]
    p=track(F/'upper.csv','layout,C1,price (historical discrete only)')
    discrete={r['layout']:float(r['price']) for r in csv.DictReader(p.read_text(encoding='utf-8-sig').splitlines()) if r['family']=='C1'}
    need(all(abs(2*discrete[k]-v)<1.e-11 for k,v in PRICES.items()),'ver_1 multiplier')
    parts=[]
    archive_error=np.zeros(3)
    allcounts=[]
    for g in range(25,35):
        r=roster[g]
        need(r['role']=='dev' and r['family']=='C1','roster')
        with np.load(track(BASE/f'Phase_3/stage_1/T03-A/registry/{g}.npz','free,rho,N,member_role'),allow_pickle=False)as x:
            free,rho,forces,roles=(x[k] for k in ('free','rho','N','member_role'))
        with np.load(track(BASE/f'Phase_3/stage_2/S2-03/work/artifacts/design/g{g}/operator.npz','G,N,100_z'),allow_pickle=False)as y:
            J,fo,order=(y[k] for k in ('G','N','100_z'))
        n=len(roles)
        nz=len(order)
        need(n==int(r['members']) and nz==int(r['free_z']) and J.shape==(n,len(free)),'shape')
        need(np.all(np.diff(free)>0) and np.all(np.sort(order)==np.flatnonzero(free%3==2)),'station order')
        need(np.array_equal(forces,fo) and forces.shape==(n,2) and np.all((rho>=0)&(rho<=1.000001)),'two loads / rho')
        for a in (J,forces,rho):
            need(a.dtype==np.float64 and np.isfinite(a).all(),'binary64')
            aa=np.abs(a)
            need(np.all((aa==0)|((aa>1.e-90)&(aa<1.e10))),'square scaling')
        need(len(free)<4096,'length bound')
        channels=free[order[:(nz*35+99)//100],None]+np.array([-2,-1,0])
        sites=np.searchsorted(free,channels)
        need(np.array_equal(free[sites],channels) and len(sites)==int(r['p_XYZ35']),'same stations')
        idx=order[:(nz*55+99)//100]
        need(len(idx)==int(r['p_Z55']),'Z stations')
        norms=np.column_stack([np.sqrt((J[:,sel]**2).sum(axis=1)*(forces**2).sum(axis=1)/2)/SIGMA
                               for sel in (idx,sites.ravel(),slice(None))])
        need(np.all((norms==0.)|(norms>1.e-60)) and np.max(norms)<1.e6,'template scale')
        kinds,rev,count=np.unique(roles,return_inverse=True,return_counts=True)
        need(len(kinds)==3,'class')
        den=30*count[rev]
        for d in (.1,.25):
            sel=(historical['g']==g)&(historical['d']==d)
            need(np.array_equal(historical['rod'][sel],np.arange(1,n+1)) and
                 np.allclose(historical['w'][sel]*2/10,1./den,atol=1.e-16,rtol=0),'rod key or prior')
            dist=norms*(d/(1.-rho*d))[:,None]
            archive_error=np.maximum(archive_error,np.max(abs(dist-historical['D'][sel][:,cols]),axis=0))
        parts.append((np.full(n,g),np.arange(1,n+1),roles,den,rho,norms))
        allcounts.append(dict(g=g,n=n,classes=dict(zip(kinds.tolist(),count.tolist())),fold=r['fold'],
                              n_channels=[len(idx),sites.size,len(free)]))
        del J,fo,aa,a
        peak()
    g,rod,roles,den,rho,norms=[np.concatenate(x) for x in zip(*parts)]
    need(len(g)==18128 and abs(math.fsum(1./den)-1.)<1.e-14 and archive_error.max()<3.e-11,'nominal cross-check')
    return g,rod,roles,den,rho,norms,allcounts,archive_error

def exp_polynomial(x):
    """Taylor exp(x/1024) to degree 16, then ten squarings, -64 <= x <= 313."""
    u=x/1024.
    y=1.+u/16.
    for k in range(15,0,-1):
        y*=u
        y/=k
        y+=1.
    for k in range(10):
        y*=y
    return y

def cdf_table():
    t=np.arange(10*GRID+1,dtype='f8')/GRID
    density=exp_polynomial(-.5*t*t)*.39894228040143267794
    raw=np.empty_like(t)
    raw[0]=.5
    raw[1:]=.5+np.cumsum(density[:-1]+density[1:])/(2*GRID)
    err=float(np.max(abs(raw-ndtr(t))))
    need(err<CDF_EPS,'cdf table check')
    return raw,err

def cdf(x):
    xt=np.minimum(np.abs(x),10.)*GRID
    l=np.minimum(xt.astype(np.int32),10*GRID-1)
    a=TABLE[l]
    y=a+(xt-l)*(TABLE[l+1]-a)
    return np.where(x<0.,1.-y,y)

def witness(D,den,price):
    """Propose the maximizer. Not used as an enclosure until checked independently."""
    target=den*price
    need(np.min(target)>1.,'positive root regime')
    log_target=np.log(target)
    low,high=D[:,0],D[:,-1]
    active=(low<2*CAP)&(high*CAP>=log_target)
    part=D[active]
    t=log_target[active]
    z=np.full(len(D),CAP)
    if not len(t):
        return z
    v=np.maximum(np.minimum(np.sqrt(2*t),high[active]),low[active])
    x=np.minimum(CAP,.5*v+t/v)
    # Newton for a convex log-MGF, safeguarded at the tail.
    tail=-.5*part
    for _ in range(9):
        weights=(tail+x[:,None])*part
        np.maximum(weights,-70.,out=weights)
        np.exp(weights,out=weights)
        a=weights.sum(axis=1)
        b=np.einsum('ij,ij->i',part,weights)
        nx=np.minimum(CAP,x+(t-np.log(a/D.shape[1]))*(a/b))
        if np.max(abs(nx-x))<1.e-10:
            break
        x=nx
    z[active]=x
    return z

def search(D,den):
    """Convex dual derivative brackets the best element of each ver_2 grid."""
    trail=[]
    def phase(prices):
        cache={}
        def at(i):
            if i not in cache:
                price=prices[i]
                z=witness(D,den,price)
                slope=BUDGET-ndtr(-z).sum()
                dual=price*BUDGET+np.sum(np.maximum(ndtr(D-z[:,None]).mean(axis=1)/den-price*ndtr(-z),0.))
                cache[i]=(float(dual),float(slope),price,z)
                trail.append([float(price),float(slope),float(dual)])
            return cache[i]
        l,h=-1,len(prices)
        while h-l>1:
            j=(l+h)//2
            if at(j)[1]>=0:h=j
            else:l=j
        best=min((at(j) for j in (l,h) if 0<=j<len(prices)),key=lambda r:r[0])
        return best
    p=phase(np.geomspace(.004,.025,13))[2]
    _,_,p,z=phase(np.geomspace(.75*p,1.33*p,9))
    return float(p),z,trail

def ratio(D,z,target):
    # Root sign enclosure. No calls to exp/log/ndtr here.
    x=(z[:,None]-.5*D)*D
    np.maximum(x,-64.,out=x)
    need(x.max()<=313.,'ratio exponent')
    r=exp_polynomial(x).mean(axis=1)/target
    return r

def enclose(D,den,price,z):
    """Bracket any finite maximizer, including roots beyond the historical cutoffs."""
    target=price*den
    lo=np.maximum(0.,z-GAP)
    hi=np.minimum(CAP,z+GAP)
    left=ratio(D,lo,target)
    right=ratio(D,hi,target)
    # Ambiguous brackets are widened, never accepted as exact.
    fail=(left>=1.-2.e-9)|((right<=1.+2.e-9)&(hi<CAP))
    rescued=int(fail.sum())
    if rescued:
        l=np.zeros(rescued)
        h=np.full(rescued,CAP)
        DD=D[fail]
        for _ in range(32):
            mid=.5*(l+h)
            q=ratio(DD,mid,target[fail])
            l=np.where(q<1.-2.e-9,mid,l)
            h=np.where(q>1.+2.e-9,mid,h)
        lo[fail],hi[fail]=l,h
        left[fail]=ratio(DD,l,target[fail])
        right[fail]=ratio(DD,h,target[fail])
    need(np.all(left<1.-2.e-9) and np.all((right>1.+2.e-9)|(hi==CAP)),'unbracketed')
    tail=(hi==CAP)&(right<=1.+2.e-9)
    tail12=tail&(right<1.-2.e-9)
    at25=np.ones(len(D))*2
    if tail.any():
        at25[tail]=ratio(D[tail],np.full(int(tail.sum()),25.),target[tail])
    tail25=tail&(at25<1.-2.e-9)
    # For a certified right tail, improve the left witness to the cutoff.
    lo[tail12]=12.
    lo[tail25]=25.
    hi[tail]=np.inf
    q=np.zeros(len(D))
    q[~tail]=np.maximum(cdf(-hi[~tail])-CDF_EPS,0.)
    power=np.minimum(1.,cdf(D-lo[:,None]).mean(axis=1)+CDF_EPS)
    terms=np.maximum(power/den-price*q,0.)
    terms=np.minimum(terms,1./den)
    total=BUDGET*price+float(terms.sum())
    up=min(1.,math.ceil((total+ARITH)*1e8)/1e8)
    # Independent point value at witness z on the upward-inflated distance grid.
    approx=price*BUDGET+float(np.maximum(ndtr(D-z[:,None]).mean(axis=1)/den-price*ndtr(-z),0.).sum())
    need(approx<=up and up-approx<2.e-5,'excess width')
    info=dict(point_witness=approx,upper_outward=up,guard_over_point=up-approx,
              evaluated_sum=total,pooled_q_witness=ndtr(-z).sum(),
              tail_gt12=int(tail12.sum()),tail_gt25=int(tail25.sum()),uncertain_at_12=int((tail&~tail12).sum()),
              uncertain_at_25=int((tail&(abs(at25-1.)<=2.e-9)).sum()),n_zero=int((D[:,-1]==0.).sum()),
              max_finite_bracket=np.max((hi-lo)[~tail]),fallback=rescued)
    return info,dict(z_lo=lo,z_hi=hi,q_lower=q,power_upper=power,term_upper=terms,gt25=tail25)


def arrayfile(name,cols):
    p=W/name
    if BUILD and not p.exists():
        with p.open('xb') as f:
            np.savez_compressed(f,**cols)
    with np.load(p,allow_pickle=False) as z:
        need(set(z.files)==set(cols),name)
        for k,v in cols.items():
            need(np.array_equal(z[k],v),name+' '+k)
    outputs[name]=digest(p)
def main():
    global TABLE
    start=time.perf_counter()
    if BUILD:
        OUT.mkdir(exist_ok=True)
    before=pools()
    g,rod,roles,den,rho,norms,counts,archive_error=assemble()
    TABLE,table_err=cdf_table()
    # Unit checks for the two infinite endpoints and invisible rods.
    need(np.array_equal(ratio(np.zeros((2,4)),np.array([0.,12.]),np.ones(2)),np.ones(2)),'zero template')
    invisible_sup=[max(0.,w-lam) for w,lam in [(.1,.2),(.2,.1),(.2,.2)]]
    need(invisible_sup==[0.,.1,0.],'zero sign')
    star=ndtri(.95)+ndtri(.8)
    tracks={}
    rows=[]
    needed=[]
    seconds={}
    print('Input checks',len(g),archive_error,'seconds',round(time.perf_counter()-start,2),flush=True)
    for j,(key,p0) in enumerate(PRICES.items()):
        t=time.perf_counter()
        s=norms[:,j]
        D10=s*.1/(1.-rho*.1)
        D25=s*.25/(1.-rho*.25)
        req=star/(s+star*rho)
        for i in range(len(g)):
            needed.append(dict(layout=key,g=int(g[i]),rod=int(rod[i]),role=roles[i],class_n=int(den[i]//30),
                               w=1./den[i],s=s[i],rho=rho[i],D10=D10[i],D25=D25[i],
                               d_needed_80_given_5=req[i],below_at10=int(D10[i]<star),below_at25=int(D25[i]<star)))
        for grid in (64,128,256):
            d=.10+.15*np.arange(1,grid+1)/grid
            D=(1.+RHO_UP)*(s[:,None]*d)/(1.-rho[:,None]*d)
            need(np.all(np.diff(D,axis=1)>=0.) and np.max(D)<1.e6, 'distance envelope')
            ps,zs,trail=search(D,den)
            tracks[key+'_'+str(grid)]=trail
            trace={'g':g,'rod':rod,'weight_den':den}
            for method,p,z in [('fixed_v1',p0,witness(D,den,p0)),('grid_v2',ps,zs)]:
                info,arrays=enclose(D,den,p,z)
                rows.append(dict(layout=key,grid=grid,price_rule=method,price=p,n_graph=10,n_rod=len(g),
                                 fp_budget=.05,sum_q_budget=BUDGET,**info,
                                 d_grid_worst_gap=1./grid,d_input_rel_pad=RHO_UP,cdf_abs_pad=CDF_EPS,
                                 sum_pad=ARITH,max_archive_abs=archive_error[j],
                                 D10_lt_star=int((D10<star).sum()),D25_lt_star=int((D25<star).sum()),
                                 D10_lt_star_weight=float((1./den[D10<star]).sum()),
                                 D25_lt_star_weight=float((1./den[D25<star]).sum()),
                                 qualification='conditional_numerical_envelope_pending_review',
                                 algorithm_comparison='not_confirmed_see_prior.csv'))
                for label,col in arrays.items():
                    trace[method+'_'+label]=col
                print(key,grid,method,p,info['upper_outward'],info['tail_gt25'],round(time.perf_counter()-start,2),flush=True)
            arrayfile('bounds/'+key+'_'+str(grid)+'.npz',trace)
            peak()
        seconds[key]=time.perf_counter()-t
    need(len(needed)==54384 and len(rows)==18,'coverage')
    checkfile('bounds/necessary.csv',csvbytes(needed))
    checkfile('upper.csv',csvbytes(rows))
    checkfile('bounds/search.json',(json.dumps(tracks,indent=2)+'\n').encode())
    meta=dict(inputs=sources,outputs=outputs,counts=counts,endpoint_abs_max=archive_error.tolist(),
              budget=1.5,unit_zero_sup=invisible_sup,D_star=star,max_cdf_table_diff=table_err,
              cdf_step=1./GRID,threads_start=before,threads_end=pools(),python=sys.version,
              cpu=platform.processor(),numpy=np.__version__,scipy=scipy.__version__,
              peak_bytes=peak(),seconds_by_layout=seconds,wall=time.perf_counter()-start,
              failures=[],scope='archive conditional numeric relaxation only')
    dest=OUT/'run.json'
    if BUILD and not dest.exists():
        with dest.open('x',encoding='utf-8',newline='\n')as f:
            json.dump(meta,f,ensure_ascii=False,indent=2)
            f.write('\n')
    old=json.loads(dest.read_text(encoding='utf-8'))
    need(old['outputs']==outputs,'output identity')
    for prev,now in zip(old['inputs'],sources):
        if prev['sha256']!=now['sha256'] and 'astra_phase3_stage3_todo' in now['path']:
            print('NOTE live registration changed; verify L167-170')
        else:
            need(prev['sha256']==now['sha256'] and prev['path']==now['path'],'source identity')
    print('PASS 18 upper rows, 54384 rod rows',meta['wall'],meta['peak_bytes'],flush=True)
if __name__=='__main__':
    main()

