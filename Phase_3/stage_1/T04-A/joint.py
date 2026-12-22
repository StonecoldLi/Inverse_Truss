"""Combine exact static coefficient with first-order modal features using a shared physical d."""
def hybrid(a,b,h,u,v):
    # log LR = b c - a c²/2 + v d - u d²/2, c=d/(1-hd).
    # Evaluate endpoints and real stationary points of the quartic numerator.
    m=len(a)
    def logbf(d):
        c=d/(1-h*d)
        return c*(b-.5*a*c)+d*(v-.5*u*d)
    d=np.where(logbf(.8)>0,.8,0.)
    ix=np.where(u>1.e-22)[0]
    J=np.zeros((len(ix),4,4))
    J[:,1,0]=J[:,2,1]=J[:,3,2]=1
    pol=np.stack([b+v,-a-b*h-u-3*v*h,3*h*(u+v*h),-h*h*(3*u+v*h)],axis=-1)
    J[:,:,3]=-pol[ix]/(u[ix]*h[ix]**3)[:,None]
    roots=np.linalg.eigvals(J)
    for z in roots.T:
        guess=d.copy()
        guess[ix]=z.real.clip(0,.8)
        # Refine numerically near a multiple or ill-conditioned root.
        for _ in range(3):
            q=1-h*guess
            f=b-(a+h*b)*guess+(v-u*guess)*q**3
            df=-a-h*b-u*q**3-3*h*(v-u*guess)*q*q
            guess=np.where(abs(df)>1e-20,guess-np.divide(f,df,out=np.zeros_like(f),where=abs(df)>1e-20),guess).clip(0,.8)
        d=np.where(logbf(guess)>logbf(d),guess,d)
    base=coef(a,b,h)[1];d=np.where(logbf(base)>logbf(d),base,d)
    peak=logbf(d)
    for w in np.linspace(0,.8,17):assert np.all(logbf(w)<=peak+1.e-7*(1+abs(peak)))
    return d,peak
def joint_prob(a,b,h,u,v,d,peak,i):
    def part(ix,ends,n):
        z,w=rules[n];mid=d[ix,None];up=ends[:,None]
        dx=up*z**3;x=mid+dx
        c0=mid/(1-h[ix,None]*mid)
        dc=dx/((1-h[ix,None]*mid)*(1-h[ix,None]*x))
        ll=dc*(b[ix,None]-a[ix,None]*(c0+.5*dc))+dx*(v[ix,None]-u[ix,None]*(mid+.5*dx))
        assert np.max(ll,initial=0)<1.e-5
        return ends*(np.exp(ll)@(w*(3*z**2)))
    def integ(ix,n):return part(ix,.8-d[ix],n)-part(ix,-d[ix],n)
    m=len(h);ix=np.arange(m);val=integ(ix,16);maxerr=0.
    for n in [32,64,128,256]:
        new=integ(ix,n);err=abs(new-val[ix])/np.maximum(new,1.e-300)
        val[ix]=new
        maxerr=max(maxerr,np.max(err[err<=1.e-7],initial=0))
        ix=ix[(err>1.e-7)|(new<=0)]
        if not len(ix):break
    assert not len(ix),(len(ix),a[ix[:3]])
    p=expit(logsumexp(peak+np.log(val/.8))-np.log(m));lo=hi=''
    if i is not None:
        ii=np.array([i])
        offset=part(ii,np.array([-d[i]]),256)[0]
        def quant(q):
            return brentq(lambda x:part(ii,np.array([x-d[i]]),256)[0]-offset-q*val[i],0.,.8)
        lo,hi=quant(.025),quant(.975)
    return p,lo,hi,maxerr
def dynamic(g):
    x=cache_load(g);ids=x['ids'];ref={k:j for j,k in enumerate(ids)}
    data=load(f'modal/data/{g}.npz');p=int(x['p']);s=x['sigma'];m=len(ids)
    assert set(data['row'])==set(x['row']) and data['valid'].shape==(40,6) and data['valid'].dtype==bool
    assert data['shape_T'].shape==(m,6*p) and data['freq_T'].shape==(m,6)
    out=[];prep=[]
    t=tic()
    T=(x['T'][:,:p]/(np.sqrt(2)*s)).reshape(m,-1)
    h=x['rho'];a=np.einsum('ij,ij->i',T,T)
    idx=np.arange(m);prep0=elapsed(t)
    for name in ['freq','shape','joint']:
        static_cost=2*p if name=='joint' else 0
        # paired feature extraction requires 9 poles and 8 visible shapes per read
        count=static_cost+9+8*p
        cost=costs(p,count,count,2 if static_cost else 0,2 if static_cost else 0,dynamic=1)
        tm=0
        for j,row in enumerate(data['row']):
            t=tic();k=int(np.flatnonzero(x['row']==row)[0]);mask=data['valid'][j]
            assert mask.any()
            vt=[];yt=[]
            for label,w in [('freq',mask),('shape',np.repeat(mask,p))]:
                if name in [label,'joint']:
                    vt.append(data[label+'_T'][:,w]);yt.append(data[label+'_y'][j,w])
            mat=np.concatenate(vt,axis=1);y=np.concatenate(yt)
            assert np.isfinite(y).all() and np.isfinite(mat).all()
            u=np.einsum('ij,ij->i',mat,mat);v=mat@y
            z2=y@y
            if name=='joint':
                ys=(x['delta'][k,:p]/(np.sqrt(2)*s)).ravel()
                b=T@ys;z2+=ys@ys
                d,peak=hybrid(a,b,h,u,v)
            else:
                d=coef(u,v,np.zeros(m))[1];peak=d*(v-.5*u*d)
            r,_=rank(np.sqrt(np.maximum(0,z2-2*peak)),d,np.sqrt(z2),idx,ids)
            r['ms']=elapsed(t)
            t=tic();first=ref.get(r['first'])
            pr=joint_prob(a,b,h,u,v,d,peak,first) if name=='joint' else posterior(u,v,np.zeros(m),first)
            out.append(rows_out(r,g,row,name,'A0',cost,len(y)+static_cost,elapsed(t),pr,int(mask.sum())))
        prep.append(dict(g=g,condition=name,prep_ms=prep0 if name=='joint' else 0.,dim='variable',sigma_floor=int((s==.01).sum()),**cost))
    return out,prep
