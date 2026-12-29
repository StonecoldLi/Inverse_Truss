"""Perturbation challenge on the same raw windows, with new observations.
Orthonormal-energy bound is conditional on an actual window-average error bound.
"""
from observable_bound import *
def profile(kind,n):
    m=np.arange(1,n+1,dtype=float)
    if kind=='mix':b=(m<=2)/np.sqrt(2.)
    elif kind=='local':
        # 2 times integral of sin(n*pi*s)*cos(2*pi*(s-.5)), s in [.25,.75]
        b=.5*np.sin(np.pi*m/2)*(np.sinc((m-2)/4)+np.sinc((m+2)/4))
        b[1::2]=0.
    elif kind=='B1':b=(m==1).astype(float)
    elif kind=='B2':b=(m==2).astype(float)
    else:raise ValueError(kind)
    return b
def cell(kind):
    def sinmean(n):
        s=s0
        return np.sin(n*np.pi*s)*np.sinc(.025*n)
    if kind=='mix':return (sinmean(1)+sinmean(2))/np.sqrt(2.)
    if kind=='local':
        f=lambda x: -np.cos(np.pi*np.clip(2*(x-.25),0.,1.))/(2*np.pi)
        return (f(s0+.025)-f(s0-.025))/.05
    return sinmean(int(kind[1]))
def series(z,kind,j,a,d,m):
    L=z['L'][j,None];rho=z['rho'][j,None];N=z['N'][j]
    b=profile(kind,m)
    k2=(np.arange(1,m+1)*np.pi)**2
    env=EA/L*(1-rho)/rho
    n=N.copy()
    for _ in range(6):
        x=n*L/(EA*(1-d));p=L/(EA*(1-d))
        for w,bsq in zip(k2,b**2):
            if not bsq:continue
            h=L**2/(w*EI*(1.-d));v=h*n
            const=w*bsq*(a[:,None]**2)/(4*L)
            x+=const*v*(2.+v)/(1.+v)**2
            p=p+2*const*h/(1.+v)**3
        err=n+env*x-N/rho
        if np.max(abs(err))<1.e-8:break
        n=n-err/(1+env*p)
    assert abs(err).max()<1e-8
    return x-N*L/EA
def read_obs():
    fmt=lambda r:np.array([float(r['z'+str(k+1)])for k in range(16)])
    data={(r['epoch'],int(r['edge'])):fmt(r)for r in read(R/'window_ordinates.csv')}
    inj={(r['kind'],int(r['edge']),int(r['den']),int(r['sign'])):fmt(r)-data['22',int(r['edge'])]for r in read(R/'window_injected_ordinates.csv')}
    train=np.stack([w-data['22',j]for (t,j),w in data.items() if t=='23'])
    return data,inj,train
def setup(z,kind,den,d,vals,cuts,obs):
    data,inj,train=obs
    tags=[(kind,id,den,s)for id in z['edges']for s in [-1,1]]
    j=np.repeat(np.arange(11),2)
    a=z['L'][j]*np.tile([-1,1],11)/den
    x=series(z,kind,j,a,d,63);x2=series(z,kind,j,a,d,127)
    err=abs(x-x2).max();assert err<2.e-11
    f=profile(kind,63)
    if kind!='local':
        y=actual(z,j,np.full(len(j),d),f[None,:2]*a[:,None])
        assert np.max(abs(x-y))<1e-12
    Q1=np.eye(16)-X@np.linalg.pinv(X);M=np.c_[X,S];Q2=np.eye(16)-M@np.linalg.pinv(M)
    residual=lambda y,Q:np.linalg.norm(y@Q,axis=-1)
    cut1=max(residual(train,Q1));cut2=max(residual(train,Q2))
    bg=np.stack([data['24',v]-data['22',v]for v in z['edges']])
    gap=np.tile(bg,(len(j),1,1));ii=np.arange(len(j))
    gap[ii,j]=np.stack([inj[key]for key in tags])
    cert1=residual(gap[ii,j]-a[:,None]*cell(kind),Q1)<=cut1+1e-12
    coeff=np.stack([vals['all'][key] for key in tags])
    target=abs(a)*np.linalg.norm(f)
    cert2=np.linalg.norm(coeff,axis=-1)-cuts['all']<=target+1e-12
    # Independently check below that the finite 63-term reference satisfies this bound.
    # The operational bound uses the measured vector and calibration only.
    beta=A/I*.05*np.maximum(0.,residual(gap,Q1)-cut1)**2
    assert np.all(beta[ii,j][cert1]<=cshape(a[:,None]*f[None,:])[cert1]+1.e-12)
    out=dict(coverE=cert1,cover2=cert2,beta=beta,fit=residual(gap,Q2)<=cut2+1.e-12)
    result=dict(kind=kind,soft=z['soft'],den=den,d=d,n=len(j),cut_E=cut1,cut_model=cut2,
        energy_relative=abs(np.sum(f*f)/(.5 if kind=='local'else 1.)-1.),diff_um=err*1.e6,
        norm_ok=cert2.sum(),energy_ok=cert1.sum(),fit_ok=out['fit'][ii,j].sum(),pos=(beta[ii,j]>0).sum(),
        median_ratio=np.median(np.linalg.norm(coeff,axis=-1)/target))
    return j,tags,a,x,out,result
def run():
    obs=read_obs();vals,cuts=measured();rows=[];qa=[]
    for soft in [0,1]:
        z=model(soft)
        for den in [1000,3000]:
            for k,kind in enumerate(['B1','B2','mix','local']):
                for c,case in enumerate(['B','BM']):
                    d=.15*c
                    j,tags,a,x,aux,meta=setup(z,kind,den,d,vals,cuts,obs)
                    t=np.repeat(np.arange(len(j)),128);qa.append(meta)
                    noise=np.random.default_rng([20261227,761,soft,den,k,c]).standard_normal((len(t),42))
                    rec=estimate(z,j[t],x[t],noise,case,den,'all',vals,cuts,np.zeros((len(t),2)),t,tags,1.25,extra=aux)
                    for q in rec:rows.append(dict(wave=kind,**q))
                    if soft==0 and den==1000 and not c:
                        print(meta)
                        for q in rec:
                            if q['rule']in ['joint','two_tests','combined','reject_shape','energy']:print(q['rule'],*[round(float(q[name]),6)for name in ['nonzero','U_um_before','U_um_after','U_um_worse']])
    save('shape_failure.csv',rows);save('shape_failure_qa.csv',qa)
if __name__=='__main__':run()
