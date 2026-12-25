"""S2-04 v1.0.2. Single-frame inference. No labels, loaders or scoring."""
import numpy as np
from time import perf_counter
from numpy.linalg import norm
BRANCHES=('physics','0a-P','B11-S')
def a0_interval(dot,energy,rho,cap):
    """Selected-rod physical interval, not an interval centered at an iterate."""
    if not (np.isfinite([dot,energy,rho,cap]).all() and energy>0 and cap>0
            and 1-.8*rho>0 and cap==.8/(1-.8*rho)):
        raise ValueError("invalid physical interval inputs")
    mid=dot/energy
    half=1.959963984540054/np.sqrt(energy)
    l=max(0.,mid-half)
    h=min(cap,mid+half)
    if l>h:
        return '',''
    def inverse(c):
        if c==cap:return .8
        return max(0.,min(.8,c/(1+rho*c)))
    return inverse(l),inverse(h)

def groups(r,tol,k):
    order=np.argsort(r,kind='stable')
    i=first=overflow=0
    while i<len(order):
        n=i+1
        while n<len(order) and r[order[n]]<=r[order[i]]+tol:n+=1
        if i==0:first=n
        if n>k:
            overflow=n-i
            break
        i=n
    return order[:i],first,overflow

class Solver:
    branches=BRANCHES
    @staticmethod
    def proposal(delta):
        return delta
    def __init__(self,M,C,proxy,mc):
        self.M,self.C,self.proxy,self.mc=M,C,proxy,mc
        mc.check_model(M,C)
    def solve(self,obs,known=None):
        M=self.M
        start=perf_counter()
        if (obs.shape!=(M['q'],) or obs.dtype!=np.float64 or not np.isfinite(obs).all()
            or (known is not None and not (0<=known<M['m']))):raise ValueError('invalid input')
        y=M['W']@obs
        z=norm(y)
        tol=1.e-7+1.e-10*z
        U=M['U']
        if known is None:
            fit=self.mc._fit(M,obs[None,:])
            al,_,num=self.mc.decide(fit,self.C,'mc')
            alarm=bool(al[0])
            c=fit['c'][0]
            dot=fit['dot'][0]
            r=np.sqrt(np.maximum(0.,z*z-c*(2*dot-c*M['a'])))
            ok=np.flatnonzero(M['ok'])
            ind,group,overflow=groups(r[ok],tol,10)
            ix=ok[ind]
            score=fit['score'][0]
            pval=num[0]/10000.
        else:
            ix=np.array([known]);group=1;overflow=0
            dot=np.zeros(len(U));c=dot.copy()
            dot[ix]=U[ix]@y
            c[ix]=np.clip(dot[ix]/M['a'][ix],0.,M['cap'][ix])
            alarm=True
            score=pval=''
        ids=[M['ids'][i] for i in ix]
        T=U[ix];rho=M['rho'][ix];n=len(ix)
        opt=c[ix]/(1+rho*c[ix])
        t=(perf_counter()-start)*1000
        pool=dict(pool='|'.join(ids),pool_n=n,first_group=group,overflow=overflow,score=score,p_mc=pval,
                  gate=int(alarm) if known is None else '',screen_ms=t,ynorm=z)
        result=[];trace=[]
        def forward(a,d):return T[a]*(d/(1-rho[a]*d))[:,None]
        def emit(branch,step,d,r,fe,jac,batches,clipped,stops,ms):
            t0=perf_counter()
            order,first,cross=groups(r,tol,3)
            pre=[ids[j] for j in order]
            best=r[order[0]] if len(order) else (min(r) if n else z)
            better=z-best>tol
            valid=alarm and ((better and len(pre)>0) or known is not None)
            lst=pre if valid else []
            publish=valid and first==1 and d[order[0]]>0
            pred=lo=hi=''
            member=''
            if publish:
                a=order[0];i=ix[a]
                member=ids[a];pred=float(d[a])
                lo,hi=a0_interval(dot[i],M['a'][i],rho[a],M['cap'][i])
            fail=('empty_pool' if not n else 'top_tie' if not pre else
                  'no_improvement' if not better and known is None else '')
            reason=fail if alarm else ''
            result.append(dict(method=branch if step==0 else branch+str(step),branch=branch,step=step,
                  pre='|'.join(pre),issued='|'.join(lst),tie_n=first,cross_n=cross,
                  refused=int(alarm and not valid),reason=reason,member_hat=member,d_hat=pred,lo=lo,hi=hi,
                  best_r=best,improved=int(better),fe=fe,jac=jac,proxy_batches=batches,clips=clipped,
                  stopped=stops,diverged=0,failed=0,online_ms=t+ms+1000*(perf_counter()-t0)))
        allix=np.arange(n)
        t0=perf_counter()
        opt=np.clip(opt,0,.8)
        exact=norm(y-forward(allix,opt),axis=1)
        emit('closed',0,opt,exact,n,0,0,0,0,1000*(perf_counter()-t0))
        t0=perf_counter()
        init=np.full(n,.05);e0=y-forward(allix,init);r0=norm(e0,axis=1)
        init_ms=1000*(perf_counter()-t0)
        emit('zero',0,init,r0,n,0,0,0,0,init_ms)
        for branch in self.branches:
            d=init.copy();e=e0.copy();r=r0.copy()
            active=np.ones(n,dtype=bool)
            fe=n;jac=clips=batches=0;elapsed=init_ms
            for step in range(1,6):
                t0=perf_counter()
                a=np.flatnonzero(active)
                if len(a):
                    if branch=='physics':J=T[a]/(1-rho[a]*d[a])[:,None]**2
                    else:
                        D=self.proxy.eval(branch,ix[a],d[a])[1]
                        J=D.reshape(len(a),-1)@M['W'].T
                        batches+=1
                    jac+=len(a)
                    if not np.isfinite(J).all():raise FloatingPointError('Jacobian')
                    jn=norm(J,axis=1)
                    b=np.einsum('ij,ij->i',J,e[a])
                    delta=np.divide(b,jn**2,out=np.zeros_like(b),where=jn>1.e-7)
                    raw=d[a]+self.proposal(delta)
                    if not np.isfinite(raw).all():raise FloatingPointError('step')
                    bound=np.clip(raw,0,.8)
                    clipped=bound!=raw;clips+=int(clipped.sum())
                    direction=bound-d[a]
                    old=d[a];pre=r[a]
                    pending=(jn>1e-7)&(abs(direction)>1e-9)
                    accepted=np.zeros(len(a))
                    count=np.zeros(len(a),dtype=int)
                    for alpha in (1.,.5,.25,.125,.0625):
                        u=np.flatnonzero(pending)
                        if not len(u):break
                        cand=np.clip(old[u]+alpha*direction[u],0,.8)
                        new_e=y-forward(a[u],cand)
                        after=norm(new_e,axis=1)
                        if not np.isfinite(after).all():raise FloatingPointError('residual')
                        fe+=len(u);count[u]+=1
                        good=after<pre[u];v=u[good];idx=a[v]
                        d[idx]=cand[good];r[idx]=after[good];e[idx]=new_e[good]
                        pending[v]=False;accepted[v]=alpha
                    active[a]=accepted>0
                    elapsed+=1000*(perf_counter()-t0)
                    for j,k in enumerate(a):
                        status=('accepted' if accepted[j] else 'flat' if jn[j]<=1e-7 else
                                'rejected' if pending[j] else 'boundary' if clipped[j] else 'converged')
                        trace.append([branch,ids[k],step,old[j],pre[j],jn[j],-b[j],raw[j],int(clipped[j]),
                                count[j],accepted[j],d[k],r[k],status])
                if step in (1,3,5):
                    emit(branch,step,d,r,fe,jac,batches,clips,n-int(active.sum()),elapsed)
        return pool,result,trace

class KnownCapDiagnostic(Solver):
    """Review suggestion 2. Known position only. Trace raw is after the increment limit."""
    branches=('B11-S',)
    @staticmethod
    def proposal(delta):
        return np.clip(delta,-.15,.15)
    def solve(self,obs,known=None):
        if known is None:raise ValueError("known position required for this diagnostic")
        return super().solve(obs,known)
