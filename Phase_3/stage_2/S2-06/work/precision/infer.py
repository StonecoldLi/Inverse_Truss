"""Only allowed design fields and individual observations, no grades or file reads."""
import numpy as np

def predict(y,T,rho,role):
    # T: member by whitened channels including both loads
    h=np.array([.10,.25])
    _,cl,cnt=np.unique(role,return_inverse=True,return_counts=True)
    lp=-np.log(6.*cnt[cl])
    c=h/(1.-rho[:,None]*h)
    a=np.einsum('ij,ij->i',T,T)
    scores=[];choices=[];points=[]
    for lo in range(0,len(y),128):
        B=y[lo:lo+128]@T.T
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
