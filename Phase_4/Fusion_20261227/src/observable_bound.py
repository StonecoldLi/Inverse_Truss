"""Unlocalized 11-chord trial and conditional lower bound from the two input loads.
Assumed stress-free geometry injection only. All displacements are simulated.
"""
from shape_fusion import *
ZCR=ndtri(1.-.05/11.)
def coef(z):
    L=z['L'];rho=z['rho'];N=z['N']
    q0=rho[:,None]*N/z['k'][:,None]
    h=(z['T'].T[:,:,None]*q0[:,None,:2]).reshape(11,-1)
    # h(q)=(2+q)/(2(1+q)^2); d in [0,.25], N is between 0 and the straight-bar force.
    u=N*L[:,None]**2/(.75*np.pi**2*EI)
    assert np.min(u)>-.2
    g=(2.+u)/(2*(1.+u)**2)
    c=np.minimum(g[:,2],1.)
    r=c/np.maximum(1.,np.max(g[:,:2],axis=1))
    return q0,h,c,r
def generate(z,case,den,reps,seed):
    j=[];a=[];d=[];tags=[]
    for v,q in enumerate(z['edges']):
        forms=[(m,s)for m in [1,2]for s in [-1,1]] if case in ['B','BM'] else [(0,0)]
        if case=='H' and v:continue
        for m,sign in forms:
            ax=sign*np.eye(2)[m-1]*z['L'][v]/den
            b=A*(z['L'][v]/den)**2/(2*I)
            j.append(v);a.append(ax);tags.append(('B'+str(m),q,den,sign)if sign else ('blank',q,0,0))
            d.append(.15 if case in ['BM','M']else b/(1+b)if case=='Mstar'else 0.)
    n=len(j);t=np.repeat(np.arange(n),reps)
    gen=np.random.default_rng([20261227,751,z['soft'],den,seed])
    return np.array(j)[t],np.array(a)[t],np.array(d)[t],tags,t,gen.standard_normal((len(t),42))
def actual(z,j,d,a):
    x,_,n=rod(z['L'][j],a,d,z['N'][j],z['rho'][j],True)
    return x
def estimate(z,j,dx,noise,case,den,layout,vals,cuts,truth_shape,t,tags,sd,extra=None):
    q,h,c,r=coef(z)
    n=len(j);ids=np.arange(n)
    norm=np.linalg.norm(h,axis=1)
    clean=(z['T'][:,j].T[:,:,None]*dx[:,None,:2]).reshape(n,42)
    sigma=sd*1.e-6*np.sqrt(2.)
    Y=clean+noise*sigma
    theta=(Y@h.T)/norm**2;se=sigma/norm
    sc=theta/se;best=np.argmax(sc,axis=1);wake=sc[ids,best]>ZCR
    # Unaffected chords retain their measured 24-22 background, even after injection.
    bg=np.stack([vals[layout]['blank',v,0,0]for v in z['edges']])
    measured=np.tile(bg,(len(tags),1,1))
    for row,key in enumerate(tags):measured[row,z['edges'].index(key[1])]=vals[layout][key]
    mag=np.linalg.norm(measured,axis=-1)
    threshold=cuts[layout];use=mag.max(1)[t]>threshold
    i=np.where(use,mag.argmax(1)[t],best);alarm=wake|use
    amps=measured[t,i]*use[:,None]
    def plain(member):
        s=np.maximum(theta[ids,member],0.)
        return np.clip(s/(1.+z['rho'][member]*s),0.,.25)
    def held(member,ap,dhat):
        s,_,_=rod(z['L'][member],ap,dhat,z['N'][member,2:],z['rho'][member],True)
        return s[:,0]
    L=z['L'][i];N=z['N'][i];rho=z['rho'][i]
    T=z['T'][:,i].T
    obs=(Y.reshape(n,21,2)*T[:,:,None]).sum(axis=1)/(T*T).sum(axis=1)[:,None]
    dh=identify(L,amps,obs,N[:,:2],rho)
    none=np.zeros(n);zero=amps*0
    geom=held(i,amps,none);full=held(i,amps,dh)
    assert np.max(abs(held(i,zero,plain(i))-q[i,2]*plain(i)/(1-rho*plain(i))))<1e-12
    null,df,_=rod(L,amps,none,N[:,:2],rho)
    # Local one-sided derivative test at d=0, same simultaneous cutoff.
    zscore=((obs-null)*df).sum(1)/np.linalg.norm(df,axis=1)*np.linalg.norm(T,axis=1)/sigma
    passed=zscore>ZCR
    lowS=r[i]*np.maximum(0.,theta[ids,i]-ZCR*se[i])
    minamp=np.maximum(0.,mag[t,i]-threshold)
    lo=c[i]*A*minamp**2/(2.*I)
    lowG=lo/(1.+(1.-rho)*lo)
    def clip(y):return np.sign(q[i,2])*np.minimum(abs(full),2.*abs(q[i,2])*y)
    plans=dict(none=(best,np.zeros(n,bool),none,none),
        static=(best,wake,held(best,zero,plain(best)),plain(best)),
        same_straight=(i,alarm,held(i,zero,plain(i)),plain(i)),
        shape_only=(i,alarm,geom,none),
        joint=(i,alarm,full,dh),
        two_tests=(i,alarm,np.where(passed,full,geom),dh*passed),
        static_bound=(i,alarm,clip(lowS),dh),
        shape_bound=(i,alarm,clip(lowG),dh),
        combined=(i,alarm,clip(np.maximum(lowS,lowG)),dh))
    if extra is not None:
        lobe=extra['beta'][t,i]*c[i]
        weak=lobe/(1.+(1.-rho)*lobe)
        consistent=extra['fit'][t,i]
        plans['reject_shape']=(i,alarm&consistent,clip(np.maximum(lowS,lowG)),dh)
        plans['energy']=(i,alarm,clip(np.maximum(lowS,weak)),dh)
    # Only now compare to truth under holdout C.
    truth=dx[:,2]
    theta0=(clean*h[j]).sum(1)/norm[j]**2
    assert np.min(abs(truth)-abs(q[j,2])*r[j]*theta0)>-1.e-12
    certS=(theta[ids,j]-ZCR*se[j]<=theta0+1.e-12)
    certG=np.linalg.norm(measured[t,j]-truth_shape,axis=1)<=threshold+1.e-12
    gcover=mag[t,j]<=threshold
    if extra is not None:certG=extra['cover2'][t]
    out=[]
    for name,(k,on,proposal,dp) in plans.items():
        a=proposal*on;act=abs(a)>1.e-14
        same=k==j
        cert=same&certS&(certG|gcover)
        if name=='energy':cert=same&certS&extra['coverE'][t]
        if name in ('combined','energy'):
            assert np.max(np.where(cert,abs(truth-a)-abs(truth),0))<1.e-11
        U=z['T']*1.e6;F=z['Fshape']
        rec=dict(soft=z['soft'],den=den,case=case,layout=layout,sd_um=sd,rule=name,n=n,geo_trigger=use.sum(),screen=on.sum(),
                 select_right=(on&same).sum() if case!='H'else 0,nonzero=act.sum(),wrong_location=((act&~same).sum() if case!='H'else act.sum()),
                 shape_covered=certG.sum(),static_covered=certS.sum(),applied_certified=((cert&act).sum()if case!='H'else 0))
        for key,mat in [('U_um',U),('N_N',F)]:
            y=mat[:,j]*truth;pred=mat[:,k]*a
            base=np.sqrt((y*y).mean(0));after=np.sqrt(((y-pred)**2).mean(0))
            bad=after>base+1e-7
            if name in ('combined','energy'):assert not np.any(bad&cert)
            rec.update({key+'_'+s:v for s,v in dict(before=base.mean(),after=after.mean(),p95=np.percentile(after,95),
                worse=bad.sum(),worse_location=(bad&~same).sum()if case!='H'else 0,worst_increase=max(after-base)).items()})
        if extra is not None:
            rec.update(consistent=extra['fit'][t,j].sum(),energy_covered=extra['coverE'][t].sum(),energy_positive=(extra['beta'][t,j]>0).sum(),
                       norm_covered=extra['cover2'][t].sum())
        out.append(rec)
    return out
def run():
    vals,cuts=measured();results=[]
    for soft in [0,1]:
        z=model(soft)
        for k,case in enumerate(['B','Mstar','BM','M','H']):
            for den in [1000,3000] if k<3 else [1000]:
                j,a,d,tags,t,eps=generate(z,case,den,128 if case!='H'else 10000,k)
                dx=actual(z,j,d,a)
                for name in ['optimum','all']:
                    rec=estimate(z,j,dx,eps,case,den,name,vals,cuts,a,t,tags,1.25)
                    results+=rec
                    if name=='all' and den==1000 and not soft:
                        for q in rec:print(case,q['rule'],*[round(float(q[k]),6)for k in ['n','screen','select_right','nonzero','wrong_location','shape_covered','U_um_before','U_um_after','U_um_worse']])
    save('observable_bound.csv',results)
if __name__=='__main__':run()
