"""Only allowed design fields and individual observations, no grades or file reads."""
import numpy as np

def prefix(y,T,rho,role,levels):
    # Station, three directions, two loads. Add the incremental inner products only.
    ans=np.zeros((len(y),8));loc=np.empty((*ans.shape,3),'i2');sev=np.zeros_like(ans)
    for lo in range(0,len(y),192):
        end=min(lo+192,len(y))
        b=np.zeros((2,end-lo,len(rho)));a=np.zeros((2,len(rho)));start=0
        for i,n in enumerate(levels):
            for h,mask in enumerate([slice(2,3),slice(0,2)]):
                xt=T[:,start:n,mask,:].reshape(len(T),-1)
                yy=y[lo:end,start:n,mask,:].reshape(end-lo,-1)
                a[h]+=(xt**2).sum(1);b[h]+=yy@xt.T
            if i>=4:
                j=i-4
                ans[lo:end,j],loc[lo:end,j],sev[lo:end,j]=predict(b[0],a[0],rho,role)
            else:
                j=i+4
                ans[lo:end,j],loc[lo:end,j],sev[lo:end,j]=predict(b[0]+b[1],a[0]+a[1],rho,role)
            start=n
    return ans,loc,sev

def predict(products,a,rho,role):
    h=np.array([.10,.25])
    _,cl,cnt=np.unique(role,return_inverse=True,return_counts=True)
    lp=-np.log(6.*cnt[cl])
    c=h/(1.-rho[:,None]*h)
    scores=[];choices=[];points=[]
    for lo in range(0,len(products),128):
        B=products[lo:lo+128]
        l0=(B-.5*a*c[:,0])*c[:,0]
        l1=(B-.5*a*c[:,1])*c[:,1]
        lw=np.logaddexp(l0,l1)+lp
        line=np.arange(len(B))
        tmp=lw.copy()
        ids=[];logs=[]
        for j in range(4):
            u=tmp.argmax(1)
            ids.append(u)
            logs.append(tmp[line,u])
            tmp[line,u]=-np.inf
        s=np.stack(logs,axis=1)
        a3=np.stack(ids[:3],axis=1)
        tol=1e-10+1e-12*abs(s[:,0])
        eq=(s[:,:-1]-s[:,1:])<=tol[:,None]
        fail=eq[:,2]
        for k in [2,1,0]:
            a3[fail,k]=-1
            if k:fail=fail&eq[:,k-1]
        pr=.1+.15*np.exp(l1[line,ids[0]]-np.logaddexp(l1[line,ids[0]],l0[line,ids[0]]))
        pr[eq[:,0]]=0.
        choices.append(a3)
        points.append(pr)
        scores.append(np.logaddexp.reduce(s[:,:3],axis=1))
    return np.concatenate(scores),np.concatenate(choices),np.concatenate(points)
