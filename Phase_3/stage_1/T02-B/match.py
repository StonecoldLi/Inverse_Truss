"""Match on visible channels only. All distances are norms of residual vectors."""
from packet import *
def tau(d0):return 1e-7+1e-10*d0
def project(t,rho,z):
    den=np.einsum('ij,ij->i',t,t)
    high=.8/(1-.8*rho)
    a=np.divide(t@z,den,out=np.zeros_like(den),where=den*high**2>1e-14).clip(0,high)
    h=a/(1+rho*a)
    return np.linalg.norm(z-t*a[:,None],axis=1),h
def curve(delta):
    lo=delta[:-1];diff=np.diff(delta,axis=0)
    ss=np.einsum('ijk,ijk->ij',diff,diff)
    return lo,diff,np.divide(diff,ss[:,:,None],out=np.zeros_like(diff),where=ss[:,:,None]>1e-24)
def piece(cur,z):
    lo,v,fac=cur
    err=z-lo
    u=np.einsum('ijk,ijk->ij',err,fac).clip(0,1)
    res=err-v*u[:,:,None]
    sq=np.einsum('ijk,ijk->ij',res,res)
    j=np.argmin(sq,axis=0);idx=(j,np.arange(len(j)))
    return np.sqrt(sq[idx]),(j+u[idx])*.1
def step(t,rho,z,gradient):
    # Only the derivative is substituted. The starting residual and final FE are identical.
    diff=z-t*(.05/(1-.05*rho))[:,None]
    dot=np.einsum('ij,ij->i',gradient,diff)
    den=np.einsum('ij,ij->i',gradient,gradient)
    d=(.05+np.divide(dot,den,out=np.zeros_like(dot),where=den>1e-20)).clip(0,.8)
    res=z-t*(d/(1-rho*d))[:,None]
    return np.linalg.norm(res,axis=1),d
def order_groups(r,d0,limit):
    tol=tau(d0)
    order=np.argsort(r);v=r[order]
    ends=[];start=0
    while start<min(limit,len(v)) and np.isfinite(v[start]):
        stop=int(np.searchsorted(v,v[start]+tol,side='right'))
        ends.append(stop);start=stop
    return order,ends
def match(r,h,d0):
    ix,ends=order_groups(r,d0,3)
    group=ends[0] if ends else 0
    top=max([0]+[v for v in ends if v<=3])
    proposal=ix[:top]
    best=r[ix[0]] if group else d0
    # Rows are anonymous. Store fitted candidates before thresholding.
    return dict(score=max(d0*d0-best*best,0.),d0=d0,gap=d0-best,group=group,
        top=np.pad(proposal.astype('i4'),(0,3-top),constant_values=-1),
        d=np.pad(h[proposal],(0,3-top)),second_gap=r[ix[1]]**2-best**2 if group and len(ends)>1 or group>1 else 0.)
def screened(r,h,indices,m,d0):
    z=np.full(m,np.inf);d=np.zeros(m);z[indices]=r;d[indices]=h
    rec=match(z,d,d0)
    rec['screen']=np.pad(indices.astype('i4'),(0,10-len(indices)),constant_values=-1)
    return rec
def flat(x,n,noise):
    return (x['T'][:,:n,:2]/(np.sqrt(2)*scales(x,noise)[:2])).reshape(len(x['rho']),-1)
def proposals(x,noise):
    pts=np.array([a[:2] for a in actions(x)]);r,l=pts.T
    return x['T'][:,r,l]/(np.sqrt(2)*scales(x,noise)[l])
def choose(row,x,extra,coins):
    idx=row['top'];valid=idx>=0
    if row['score']<2.25 or row['second_gap']>6 or valid.sum()<2:return [-1]*3
    ids=idx[valid];d=row['d'][valid]
    signal=extra[ids]*(d/(1-x['rho'][ids]*d))[:,None]
    spread=np.ptp(signal,axis=0)
    peak=spread.max()
    k=int(np.flatnonzero(spread>=peak-tau(peak))[0])
    n=extra.shape[1]
    return [k,int(n*coins[0]),n-2*psize(x)+int(2*psize(x)*coins[1])]
def timems(t):return (time.perf_counter()-t)*1e3
def add(out,key,row,ms,solves):
    row.update(ms=ms,solves=solves)
    out.setdefault(key,[]).append(row)
def save_rows(file,rows):
    save(file,**{k:np.array([r[k] for r in rows]) for k in rows[0]})
def methods(x,noise,proxy):
    p=psize(x);rho=x['rho'];t=flat(x,p,noise);pick=x['pick'][:p];s=np.sqrt(2)*scales(x,noise)[:2]
    d=np.arange(9)[:,None]/10
    grids={'gridA':curve(t[None,:,:]*(d/(1-rho*d))[:,:,None])}
    grads={'stepA':t/((1-.05*rho)**2)[:,None]}
    for name,v in proxy.items():
        grids[name]=curve((v['delta'][:,:,pick,:]/s).reshape(9,len(t),-1))
        grads['step'+name]=(v['grad'][:,pick,:]/s).reshape(len(t),-1)
    return grids,grads
def compare(z,t,rho,grids,grads,out):
    m=len(t);s=time.perf_counter();d0=np.linalg.norm(z)
    ar,ah=project(t,rho,z)
    a=match(ar,ah,d0);ams=timems(s)
    add(out,'A',a,ams,m)
    for name,c in grids.items():
        start=time.perf_counter()
        dr,dh=piece(c,z)
        r=match(dr,dh,d0);dms=timems(start)
        add(out,name,r,dms,m)
        if name=='gridA':continue
        st=time.perf_counter();ia,ea=order_groups(ar,d0,10);ad=timems(st)
        st=time.perf_counter();ib,eb=order_groups(dr,d0,10);dd=timems(st)
        cap=max(({0}|set(ea))&({0}|set(eb))&set(range(11)))
        for label,idx,ms in [('A10_'+name,ia,ams+ad),(name+'10',ib,dms+dd)]:
            st=time.perf_counter()
            chosen=idx[:cap]
            r,h=project(t[chosen],rho[chosen],z)
            rr=screened(r,h,chosen,m,d0)
            add(out,label,rr,ms+timems(st),m+cap)
    for name,g in grads.items():
        start=time.perf_counter()
        r,h=step(t,rho,z,g)
        a=match(r,h,d0)
        add(out,name,a,timems(start),m)
