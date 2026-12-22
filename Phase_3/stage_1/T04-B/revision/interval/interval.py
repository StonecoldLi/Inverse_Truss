"""T04-B interval supplement. Run 'predict', then 'score' in separate isolated processes."""
import os, sys, math, json, io, time, csv, hashlib, traceback, datetime
from pathlib import Path
from collections import Counter
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import scipy, psutil, threadpoolctl
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import logsumexp

assert __debug__ and sys.dont_write_bytecode and sys.flags.isolated
step=sys.argv[1]
assert step in ('predict','score')
D=Path(__file__).resolve().parent
B=D.parents[1]
S=B.parent
A=S/'T03-A'
os.chdir(D)
stamp=datetime.datetime.now().astimezone()
t0=time.perf_counter()
cpu0=time.process_time()
inputs={}
opened=Counter()
denied=[]
key=['init']
ref=S/'T04-B_Review/boundary_ci_comparison.csv'
prior=S/'T04-A/revision/intervals/interval_sets.csv'
allow={B/'manifest.csv',B/'oof.csv'}
if step=='predict':
    allow.add(B/'raw/submitted.json')
    allow.update(A/l/f'{i}.npz' for i in range(25,55) for l in ('registry','replay'))
else:allow.update([ref,prior,B/'cases.csv'])
def audit(event,args):
    if event!='open' or isinstance(args[0],int):return
    path=Path(os.fsdecode(args[0])).absolute().resolve()
    write=args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
    if not path.is_relative_to(S.parents[1]) and not write:return
    ok=path.is_relative_to(D) or (not write and path in allow)
    opened[os.path.relpath(path,D),'w' if write else 'r']+=1
    if not ok:
        denied.append(str(path))
        raise PermissionError(path)
sys.addaudithook(audit)
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p,h=None):
    v=digest(p)
    if h:assert h==v,p
    inputs[os.path.relpath(p,D).replace('\\','/')]=v
def read(p):
    with Path(p).open('r',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def save(path,raw):
    path=Path(path)
    if path.exists():assert path.read_bytes()==raw,path
    else:
        with path.open('xb') as f:f.write(raw)
def dump(path,d):
    save(path,(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode())
def table(path,rows,fields=None):
    b=io.StringIO(newline='')
    writer=csv.DictWriter(b,fieldnames=fields or list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    save(path,b.getvalue().encode())
def check_sources():
    pin('plan.md')
    pin('interval.py')
    pin(B/'manifest.csv','ff32ab5105fcecef46ac28d8ab1aa9e7d27865bb1658693d9a3556147b99cc8c')
    hist={r['path']:r['sha256'] for r in read(B/'manifest.csv')}
    pin(B/'oof.csv',hist['oof.csv'])
    if step=='predict':
        pin(B/'raw/submitted.json',hist['raw/submitted.json'])
        ref_inputs=json.loads((B/'raw/submitted.json').read_bytes())['inputs']
        for p in sorted(allow):
            if p.is_relative_to(A):pin(p,ref_inputs[p.relative_to(S.parent).as_posix()])
    else:
        doc=json.loads(Path('prediction.json').read_bytes())
        assert all(doc['inputs'][k]==v for k,v in inputs.items())
        pin('prediction.json')
        pin('intervals.csv',doc['sha256'])
        pin(B/'cases.csv',hist['cases.csv'])
        pin(prior,'b5e4141c647c9467236ea86a366e9dcd8e41910861763f6fcd14f6befd6de850')
        pin(ref,'6f6189c297057fe937b71b8975b8774d427002c129326b7dbdca14b96c5034d0')

U=.8
# Quadrature of the log-relative density in d on subintervals split at known density levels.
gx,gw=np.polynomial.legendre.leggauss(32)
gx=(1+gx)/2
gw=gw/2
class Law:
    def __init__(self,a,b,h):
        assert a>0 and 0<h<1.0000001 and math.isfinite(b)
        self.a,self.b,self.h=a,b,h
        self.cap=U/(1-h*U)
        self.c=min(self.cap,max(0.,b/a))
        self.e=b-a*self.c if self.c in (0.,self.cap) else 0.
        self.mode=self.c/(1+h*self.c)
        self.peak=self.c*(b-.5*a*self.c)
        self.knots=sorted({0.,U,*[p for q in [0.,1.,6.,18.,48.,90.] for p in self.limits(q)]})
        l=np.array(self.knots[:-1])
        width=np.diff(self.knots)
        x=l[:,None]+width[:,None]*gx
        self.cum=np.r_[0.,np.cumsum(width*(np.exp(self.logrel(x))@gw))]
        self.total=float(self.cum[-1])
        self.logZ=self.peak+math.log(self.total/U)
        # Independent direct d-space QUADPACK check, covering both long tails.
        self.zcheck=self.independent(0.,U)
        self.zerr=abs(self.total/self.zcheck-1)
        assert self.zerr<1e-7
    def logrel(self,d):
        dc=d/(1-self.h*d)-self.c
        return dc*(self.e-.5*self.a*dc)
    def limits(self,loss):
        # On the physical domain a clipped mode has only its inward branch.
        g=abs(self.e)
        dx=2*loss/(g+math.sqrt(g*g+2*self.a*loss)) if loss else 0.
        l,r=self.c-dx,self.c+dx
        return (0. if l<=0 else l/(1+self.h*l), U if r>=self.cap else r/(1+self.h*r))
    def independent(self,l,r):
        def unnorm(d):
            c=d/(1-self.h*d)
            return math.exp(c*(self.b-.5*self.a*c)-self.peak)
        return quad(unnorm,l,r,points=[x for x in self.knots if l<x<r],epsabs=2e-14,epsrel=2e-11,limit=80)[0]
    def cdf(self,d):
        if d<=0:return 0.
        if d>=U:return 1.
        from bisect import bisect_right
        j=bisect_right(self.knots,d)-1
        l=self.knots[j]
        return float(self.cum[j]+(d-l)*(np.exp(self.logrel(l+(d-l)*gx))@gw))/self.total
    def hp(self):
        def level(t):
            l,r=self.limits(t)
            return self.cdf(r)-self.cdf(l)-.95
        drop=brentq(level,0.,90.,xtol=1e-13)
        l,r=self.limits(drop)
        assert abs(self.logrel(l)+drop)<1e-7 or (l==0. and self.logrel(l)+drop>=-1e-7)
        assert abs(self.logrel(r)+drop)<1e-7 or (r==U and self.logrel(r)+drop>=-1e-7)
        return l,r,drop

def quantiles(cdf):
    return [brentq(lambda d:cdf(d)-p,0.,U,xtol=5e-15) for p in (.025,.975)]
def compute(y,templates,rho):
    assert y.ndim==1 and templates.shape==(3,len(y)) and rho.shape==(3,)
    assert np.isfinite(templates).all() and np.isfinite(y).all()
    laws=[Law(float(t@t),float(t@y),float(h)) for t,h in zip(templates,rho)]
    u=laws[0]
    ll=np.array([w.logZ for w in laws])
    total=float(logsumexp(ll))
    weights=np.exp(ll-total)
    assert abs(sum(weights)-1)<1e-8
    weights/=sum(weights)
    def mixture(d):return sum(w*j.cdf(d) for w,j in zip(weights,laws))
    et=quantiles(u.cdf)
    l,r,drop=u.hp()
    mix=quantiles(mixture)
    def tails(l,r,terms):
        left=sum(w*j.independent(0.,l)/j.zcheck for w,j in terms)
        right=sum(w*j.independent(r,U)/j.zcheck for w,j in terms)
        return 1.-left-right,max(abs(left-.025),abs(right-.025))
    etmass,eterr=tails(*et,[(1.,u)])
    hpmass=u.independent(l,r)/u.zcheck
    mixmass,mixerr=tails(*mix,list(zip(weights,laws)))
    assert max(abs(hpmass-.95),abs(mixmass-.95),abs(etmass-.95),eterr,mixerr)<1e-6
    assert r-l<=et[1]-et[0]+1e-7
    ans=dict(et_lo=et[0],et_hi=et[1],et_mass=etmass,et_tail_error=eterr,hpd_lo=l,hpd_hi=r,hpd_mass=hpmass,
             hpd_drop=drop,mix_lo=mix[0],mix_hi=mix[1],mix_mass=mixmass,mix_tail_error=mixerr,
             w1=weights[0],w2=weights[1],w3=weights[2],z_error=max(j.zerr for j in laws),
             a=u.a,b=u.b,rho=u.h)
    return ans,2*u.peak,[j.mode for j in laws],total

def predict():
    r0=[r for r in read(B/'oof.csv') if r['condition']=='geo10']
    assert len(r0)==1200 and len({(r['g'],r['row']) for r in r0})==1200
    out=[]
    for g in range(25,55):
        key[:]=[g]
        with np.load(A/f'registry/{g}.npz',allow_pickle=False) as reg, np.load(A/f'replay/{g}.npz',allow_pickle=False) as obs:
            assert set(obs.files)=={'delta_mm','valid','sigma_mm'}
            T,h,s=reg['T'],reg['rho'],reg['sigma']
            ids={str(v):i for i,v in enumerate(reg['member_ids'])}
            delta,mask,sigma=obs['delta_mm'],obs['valid'],obs['sigma_mm']
        batch=[r for r in r0 if int(r['g'])==g]
        assert len(batch)==40 and len(ids)==len(T)==len(h)
        for r in batch:
            j=int(r['row'])
            key[:]=[g,j]
            assert np.array_equal(sigma[j],s) and mask[j].all()
            names=r['top'].split('|')
            assert r['first']==names[0] and len(set(names))==len(names)==3 and r['failed']=='0'
            idx=[ids[k] for k in names]
            y=(delta[j]/(np.sqrt(2)*s)).ravel()
            w=(T[idx]/(np.sqrt(2)*s)).reshape(3,-1)
            ans,score,amps,logZ=compute(y,w,h[idx])
            reference=float(r['logit_d'])+math.log(len(ids))-np.logaddexp(0.,-float(r['logit_in']))
            errs=dict(score_error=abs(score-float(r['score'])),
                      rate_error=max(abs(a-b) for a,b in zip(amps,map(float,r['amplitudes'].split('|')))),
                      et_endpoint_error=max(abs(ans['et_'+k]-float(r[k])) for k in ('lo','hi')),
                      list_logZ_error=abs(logZ-reference))
            assert max(errs.values())<1e-6,(key,errs)
            out.append(dict(g=g,row=j,top=r['top'],first=r['first'],**ans,**errs))
    assert len(out)==1200
    key[:]=['write predictions']
    table('intervals.csv',out)
    checks={k:max(z[k] for z in out) for k in out[0] if k.endswith('_error')}
    checks.update({k:max(abs(z[k]-.95) for z in out) for k in out[0] if k.endswith('_mass')})
    dump('prediction.json',dict(n=len(out),laws=3*len(out),inputs=inputs,sha256=digest('intervals.csv'),max_errors=checks))
    return dict(n=len(out),max_errors=checks)

def grid(z,n):
    # Audit the review's 4,001-grid shortest-interval approximation and all equal-length ties.
    law=Law(*[float(z[k]) for k in ('a','b','rho')])
    x=np.linspace(0.,U,n)
    c=x/(1-law.h*x)
    p=np.exp(np.clip(c*(law.b-.5*law.a*c)-law.peak,-700.,50.))
    F=np.r_[0.,np.cumsum(.5*(p[1:]+p[:-1])*x[1])]
    F/=F[-1]
    end=np.searchsorted(F,F+.95)
    start=np.where(end<n)[0]
    end=end[start]
    i=int(np.argmin(x[end]-x[start]))
    l,r=x[start[i]],x[end[i]]
    steps=int(min(end-start))
    ties=end-start==steps
    assert int(end[i]-start[i])==steps
    k=n-1-steps
    return dict(n=n,dx=x[1],steps=steps,min_width=steps*x[1],ties=int(sum(ties)),
                touches_upper=int(np.any(end[ties]==n-1)),lo=l,hi=r,actual_mass=law.independent(l,r)/law.zcheck,
                upper_anchored_lo=x[k],upper_anchored_mass=law.independent(x[k],U)/law.zcheck,
                exact_lo=z['hpd_lo'],exact_hi=z['hpd_hi'],exact_width=float(z['hpd_hi'])-float(z['hpd_lo']),
                upper_logrel=law.logrel(U),lower_logrel=law.logrel(float(z['hpd_lo'])),
                grid_left_logrel=law.logrel(l),grid_right_logrel=law.logrel(r))
def pair(r):return r['g'],r['row']
def score():
    pred={pair(r):r for r in read('intervals.csv')}
    fixed={pair(r):r for r in read(B/'oof.csv') if r['condition']=='geo10'}
    labs={pair(r):r for r in read(B/'cases.csv') if r['condition']=='geo10'}
    old={pair(r):r for r in read(prior) if r['arm']=='geo10'}
    review={pair(r):r for r in read(ref)}
    assert len(review)==59 and len(pred)==1200 and pred.keys()==fixed.keys()==labs.keys()==old.keys()
    grid_rows=[]
    events=[]
    changes=[]
    max_older=0.
    max_grid=0.
    planned=('et','hpd','mix')
    for k,z in pred.items():
        key[:]=list(k)
        r=fixed[k]
        ans=labs[k]
        assert all(ans[x]==v for x,v in r.items()) and r['top']==z['top'] and r['first']==z['first']==old[k]['first']
        bounds=json.loads(old[k]['sets'])
        assert len(bounds)==1
        err=max(abs(float(z['hpd_lo'])-bounds[0][0]),abs(float(z['hpd_hi'])-bounds[0][1]))
        max_older=max(max_older,err)
        assert err<1e-6
        if ans['scope'] not in ('primary','strong'):continue
        d=float(ans['d'])
        first=ans['member']==r['final_first']
        top=ans['member'] in r['final_top'].split('|')
        assert first==int(ans['valid']) and top==int(ans['top_hit']) and first==(k in review)
        record=dict(g=k[0],row=k[1],scope=ans['scope'],tier='d'+str(round(100*d)),member=ans['member'],d=d,
                    top=z['top'],first=z['first'],alarm=r['alarm'],first_hit=int(first),top_hit=int(top))
        for name in planned:
            l,h=float(z[name+'_lo']),float(z[name+'_hi'])
            record.update({name+'_width':h-l,name+'_first':int(first and l<=d<=h),name+'_top':int(top and l<=d<=h) if name=='mix' else ''})
        assert record['et_first']==int(ans['covered'])
        events.append(record)
        if first:
            old_grid=review[k]
            assert old_grid['member']==z['first'] and d==float(old_grid['truth_d'])
            check=grid(z,4001)
            delta=max(abs(float(old_grid['hpd_'+x])-check[x]) for x in ('lo','hi'))
            max_grid=max(max_grid,delta)
            assert delta<1e-10
            cov=int(check['lo']<=d<=check['hi'])
            assert cov==int(old_grid['hpd_cov'])
            changes.append(dict(g=k[0],row=k[1],member=z['first'],d=d,grid_lo=check['lo'],grid_hi=check['hi'],grid_cov=cov,
                                grid_mass=check['actual_mass'],hpd_lo=z['hpd_lo'],hpd_hi=z['hpd_hi'],hpd_cov=record['hpd_first'],
                                hpd_mass=z['hpd_mass'],changed=int(cov!=record['hpd_first'])))
            if k==('48','30'):
                grid_rows=[dict(g=k[0],row=k[1],**grid(z,n)) for n in (1001,2001,4001,8001,16001,32001,64001,128001)]
    assert len(events)==720 and len(changes)==59 and len(grid_rows)==8
    table('scored.csv',events)
    table('grid_comparison.csv',changes)
    table('grid_refinement.csv',grid_rows)
    tab=[]
    graph_ids=list(map(str,range(25,55)))
    index=np.random.default_rng(11).integers(0,30,size=(2000,30))
    for tier in ('primary','strong','d10','d25','d50','d80'):
        sub=[r for r in events if tier in (r['tier'],r['scope'])]
        counts=Counter(r['g'] for r in sub)
        assert len(counts)==30 and len(set(counts.values()))==1
        for approach in ('et_first','hpd_first','mix_first','mix_top'):
            dist,definition=approach.split('_')
            eligible=[r for r in sub if r[definition+'_hit']]
            n=len(sub)
            v=len(eligible)
            hit=sum(r[approach] for r in eligible)
            stats=dict(tier=tier,approach=approach,n=n,valid=v,covered=hit,conditional=hit/v if v else '',
                       e2e=hit/n,width=sum(r[dist+'_width'] for r in eligible)/v if v else '',
                       gain='',loss='',delta_pp='',lo_pp='',hi_pp='')
            if definition=='first':
                gain=sum(r[approach]>r['et_first'] for r in sub)
                loss=sum(r[approach]<r['et_first'] for r in sub)
                d=np.array([sum(r[approach]-r['et_first'] for r in sub if r['g']==g) for g in graph_ids])
                lo,hi=np.percentile(100.*d[index].sum(axis=1)/n,[2.5,97.5])
                stats.update(gain=gain,loss=loss,delta_pp=100*(gain-loss)/n,lo_pp=lo,hi_pp=hi)
            tab.append(stats)
    table('summary.csv',tab)
    table('failures.csv',[],['g','row','step'])
    stats=dict(n_scored=len(events),n_review=len(changes),max_grid_difference=max_grid,max_old_difference=max_older,
               changes=[r for r in changes if r['changed']],failures=0)
    dump('score.json',dict(**stats,inputs=inputs,results={p:digest(p) for p in ('summary.csv','scored.csv','grid_refinement.csv','grid_comparison.csv','failures.csv')}))
    return stats

log=dict(start=stamp.isoformat(),command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,numpy=np.__version__,
         scipy=scipy.__version__,step=step,threads=threadpoolctl.threadpool_info(),inputs=inputs)
try:
    check_sources()
    assert all(r['num_threads']==1 for r in log['threads'])
    log['result']=predict() if step=='predict' else score()
    log['threads_end']=threadpoolctl.threadpool_info()
    assert not denied and all(r['num_threads']==1 for r in log['threads_end'])
    print(log['result'])
    log['status']='ok'
except BaseException:
    log.update(status='failed',key=key,error=traceback.format_exc())
    print(key)
    raise
finally:
    log.update(wall_s=time.perf_counter()-t0,cpu_s=time.process_time()-cpu0,peak_bytes=psutil.Process().memory_info().peak_wset,
               denied=denied,opens=[dict(path=p,mode=m,n=n) for (p,m),n in opened.items()])
    Path('logs').mkdir(exist_ok=True)
    dump('logs/'+stamp.strftime('%Y%m%d_%H%M%S_%f')+'_'+step+'.json',log)
