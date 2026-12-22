"""Numerical marginalization under fixed uniform priors; log BF relative to healthy."""
rules={}
for n in [16,32,64,128]:
    t,w=np.polynomial.legendre.leggauss(n)
    rules[n]=(.5*(1+t),.5*w)

def evidence(t,rho,y):
    # l(c) = b*c - a*c^2/2. Keep the clipped mode as reference.
    a=np.einsum('ij,ij->i',t,t)
    b=t@y
    upper=.8/(1-.8*rho)
    center=np.clip(np.divide(b,a,where=a>0,out=np.zeros_like(b)),0,upper)
    peak=center*(b-.5*a*center)
    slope=b-a*center
    radius=96/np.maximum(np.sqrt(slope*slope+96*a)+np.abs(slope),1.e-100)
    left=np.minimum(center,radius)
    right=np.minimum(upper-center,radius)
    def integral(n):
        nodes,weights=rules[n]
        tot=np.zeros_like(rho)
        for bound in (-left,right):
            dx=bound[:,None]*nodes
            q=np.exp(dx*(slope[:,None]-.5*a[:,None]*dx))/(1+rho[:,None]*(center[:,None]+dx))**2
            tot+=np.abs(bound)*(q@weights)
        return tot
    z1=integral(16);z2=integral(32)
    err=max(abs(np.log(z1/z2)),default=0.)
    used=32
    if err>1.e-7:
        z1=z2;z2=integral(64)
        err=max(abs(np.log(z1/z2)),default=0.);used=64
    need(err<=1.e-7 and np.all(z2>0) and np.isfinite(z2).all(),'integral')
    return peak+np.log(z2/.8),(a,slope,center,rho,left,right,z2,used),err

def interval(packet,i):
    # Solve F(c) = (.025, .975) in displacement-coefficient offsets.
    aa,bb,cc,rr,ll,uu,zz,n=packet
    a,s,c,r,l,u,z=[q[i] for q in (aa,bb,cc,rr,ll,uu,zz)]
    nodes,weights=rules[n]
    def part(w,nodes=nodes,weights=weights):
        dc=w[:,None]*nodes
        return w*(np.exp(dc*(s-.5*a*dc))/(1+r*(c+dc))**2@weights)
    p=np.array([.025,.975])
    lo=np.full(2,-l);hi=np.full(2,u)
    left=-part(np.array([-l]))[0]
    target=p*z-left
    for k in range(43):
        mid=.5*(lo+hi)
        mask=part(mid)<target
        lo[mask]=mid[mask];hi[~mask]=mid[~mask]
    off=.5*(lo+hi)
    value=part(np.array([-l,u,*off]),*rules[n*2])
    err=float(np.max(np.abs((value[2:]-value[0])/(value[1]-value[0])-p)))
    d=np.clip((off+c)/(1+r*(off+c)),0.,.8)
    need(err<=1.e-7 and d[0]<d[1],('conditional CDF',err,d))
    return d[0],d[1],err

def marginal(t,rho,y,top,m):
    start=clock()
    v,pack,err=evidence(t,rho,y)
    p=expit(logsumexp(v)-np.log(m)) if len(v) else 0.
    q=dict(prob=p,convergence=err,order=pack[-1],interval_error='',lo='',hi='')
    if top is not None:q['lo'],q['hi'],q['interval_error']=interval(pack,top)
    q.update(prob_ms=elapsed(start))
    return v,q

def loss_tail(v,ids):
    # Only an offline audit; not available for candidate generation.
    den=np.logaddexp(logsumexp(v),np.log(len(v)))
    mass=0. if not len(ids) else np.exp(logsumexp(v[ids])-den)
    return float(np.clip(np.exp(logsumexp(v)-den)-mass,0.,1.))
