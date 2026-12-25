"""Exploratory one-pass action for vector L1 loss, before any calibration/label file is read."""
from scipy.special import erfcx,log_ndtr
from scipy.optimize import brentq
from scipy.integrate import quad
gx,gw=np.polynomial.legendre.leggauss(8)
gx=(gx+1)*.5;gw=gw*.5
def integral(z,Rm):
    # log mean of exp(z u - u^2/2) on [0, Rm]. Use the smaller CDF tail.
    z,Rm=np.broadcast_arrays(np.asarray(z,dtype=float),np.asarray(Rm,dtype=float))
    assert np.min(Rm)>=0
    out=np.empty_like(Rm)
    tiny=Rm*(1+abs(z))<.25
    if tiny.any():
        v=Rm[tiny,None]*gx
        out[tiny]=np.log(np.sum(np.exp((z[tiny,None]-.5*v)*v)*gw,axis=1))
    if (~tiny).any():
        r=Rm[~tiny];t=z[~tiny]
        upper=np.minimum(r-t,t)
        lower=upper-r
        high=log_ndtr(upper)
        low=log_ndtr(lower)
        width=low-high
        value=high+.5*t*t
        deep=upper< -6.
        if deep.any():
            a=upper[deep];b=r[deep]
            width[deep]=np.log(erfcx((b-a)/math.sqrt(2))/erfcx(-a/math.sqrt(2)))+b*(a-.5*b)
            value[deep]=np.log(.5*erfcx(-upper[deep]/math.sqrt(2)))+np.maximum(0.,(t[deep]-.5*r[deep])*r[deep])
        assert np.all(width<0)
        out[~tiny]=value+np.log(-np.expm1(width))+.5*math.log(2*math.pi)-np.log(r)
    assert np.isfinite(out).all()
    return out

def bounded_quantile(z,r,p):
    # Unit fraction of the c range.
    if r==0:return p
    assert 0<p<1
    lognorm=float(integral(z,r))
    def gap(q):
        if q==0:return -p
        if q==1:return 1-p
        return q*math.exp(float(integral(z,r*q))-lognorm)-p
    return brentq(gap,0,1,xtol=3e-15,rtol=2e-14,maxiter=150)

def scaled_quad(z,r,frac):
    if r==0:return frac,0.
    mid=min(max(0.,z),r)
    gap=abs(z-mid)
    # Integrate separately from the mode to each endpoint. Discard exp(-80) tails.
    def distance(t):
        u=min(t,160./(math.sqrt(gap**2+160.)+gap))
        return quad(lambda s:math.exp(-s*(gap+.5*s)),0,u,epsabs=1e-18,epsrel=2e-13,limit=200)[0]
    left=distance(mid)
    right=distance(r-mid)
    x=r*frac
    total=left+right
    prob=(left+math.copysign(distance(abs(x-mid)),x-mid))/total
    return prob,mid*(z-mid*.5)+math.log(total/r)

def examples():
    out=[]
    for z in [-20000.,-6000.,-80.,-6.,-2.,0.,.1,1.,3.,5.,10.,200.,10000.,20000.]:
        for r in [0.,1.e-15,2.e-6,.02,.4,1.,5.,40.,500.,8000.,24000.]:
            lg=float(integral(z,r))
            for p in [.02,.5,.96]:
                fraction=bounded_quantile(z,r,p)
                prob,ref=scaled_quad(z,r,fraction)
                out.append(dict(z=z,r=r,p=p,fraction=fraction,log_error=abs(lg-ref),cdf_error=abs(prob-p)))
    print('quadrature',len(out),max(k['log_error'] for k in out),max(k['cdf_error'] for k in out),flush=True)
    assert max(k['log_error'] for k in out)<2e-7 and max(k['cdf_error'] for k in out)<1e-6
    return out

def median_actions(x,obs):
    y=pack(x,obs)
    b=x['U']@y
    s=np.sqrt(x['a'])
    z=np.divide(b,s,out=np.zeros_like(b),where=s>0)
    r=s*x['cap']
    continuous=integral(z,r)
    ll=x['c']*b-x['cost']
    actions=[]
    for name,k in [('A0',0),('Class2',2),('Class4',4)]:
        logL=continuous if not k else logsumexp(ll[:k],axis=0)-math.log(k)
        lw=x['logclass']+logL
        j=int(np.argmax(lw))
        # Divide by the largest likelihood weight before normalizing all rods plus health.
        rest=math.fsum(np.exp(np.minimum(0.,lw-lw[j])))
        for prior in (.5,.01):
            health=(1-prior)/prior*math.exp(-float(lw[j])) if lw[j]>-700 else math.inf
            pr=1./(rest+health)
            rod='';value=''
            if pr>.5:
                rod=x['ids'][j]
                q=1-.5/pr
                if k:
                    w=np.exp(ll[:k,j]-ll[:k,j].max())
                    q0=np.cumsum(w)/w.sum()
                    value=x['amps'][np.searchsorted(q0,q,side='left'),0]
                else:
                    v=bounded_quantile(z[j],r[j],q)*x['cap'][j]
                    value=min(.8,v/(1+x['h'][j]*v))
                assert 0<value<=.8
            actions.append(dict(method=name,prior=prior,winner=x['ids'][j],model_mass=pr,rod=rod,median=value,
                z=z[j],span=r[j]))
    return actions

def all_views(g,x):
    cod=json.loads((X/'templates.json').read_bytes())
    obs=json.loads((X/'observed.json').read_bytes())
    assert sha(X/'templates.json')==obs['templates']=='7a565bb34aec5927c9b6935e060cb3d46283b181cafc0a850d500ae027f88bad'
    assert cod['design']==sha(X/'stations.csv')
    tpath=X/'templates'/(g+'.npz');mpath=X/'measured'/(g+'.npz')
    assert sha(tpath)==cod['templates'][g] and sha(mpath)==obs['measured'][g]
    with np.load(tpath,allow_pickle=False) as f:
        t={k:f[k] for k in f.files}
    with np.load(mpath,allow_pickle=False) as f,np.load(A/f'cache/{g}.npz',allow_pickle=False) as src:
        assert np.array_equal(f['U'],t['U']) and np.array_equal(f['row'],src['row'])
        assert all(np.array_equal(t[k],x[k]) for k in ('ids','role','rho','nodes','sigma'))
        t.update(delta=src['delta'],T=x['T'],delta_ue=f['delta_ue'])
        x['fix01_sd']=src['fix01_sd'];fix=src['fix01'];rs=src['row']
    u=positions()[g];p=int(x['p'])
    for name in ('geo10','gain10','geo100','fix01'):
        perm=u['gain' if name=='gain10' else 'geo']
        idx=perm if name=='geo100' else perm[:p]
        view=nominal_view(x,name,idx,False)
        yield name,view,(fix if name=='fix01' else t['delta'][:,idx,:]),rs
    layout=rows(X/'stations.csv')
    for name in ('mixGain','mixGain2','axGain2'):
        view,delta,_,_=axview(t,[v for v in layout if v['g']==g and v['condition']==name])
        yield name,view,delta,rs

def do_severity():
    info['code']['severity/plan.md']=sha(V/'plan.md')
    checks=examples();result=[];timing=[]
    for g in graphs:
        for c,view,reading,rows0 in all_views(g,nominal(g)):
            assert len(rows0)==len(reading)==40
            for r,delta in zip(rows0,reading):
                packet=dict(delta=delta,sd=view['scale'],loads=('C06','WX'),valid=np.ones_like(delta,dtype=bool),nodes=view['physical_ids'])
                t=tms()
                found=median_actions(view,packet)
                timing.append(dict(g=g,row=r,condition=c,ms=tms()-t))
                for v in found:result.append(dict(g=g,row=r,condition=c,**v))
    assert len(result)==50400
    table(log/'timing.csv',timing)
    table(V/'validation.csv',checks)
    table(V/'proposal.csv',result)
    dump(V/'receipt.json',dict(plan=sha(V/'plan.md'),code=sha(V/'integrate.py'),estimate=sha(R/'estimate.py'),
        input=sha(X/'observed.json'),tables=sha(V/'proposal.csv'),rows=len(result)))
    print(len(result),'new amplitude actions',flush=True)
