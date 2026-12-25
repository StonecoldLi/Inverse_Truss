"""Uniform response-coefficient model and two-point comparison. No case labels, no file access."""
import numpy as np
from scipy.special import log_ndtr
def log_normal_slice(left,right):
    # If the interval lies on the right, integrate using the reflected lower tail.
    side=left>0.
    top=log_ndtr(np.where(side,-left,right));bottom=log_ndtr(np.where(side,-right,left))
    return top+np.log(-np.expm1(bottom-top))
def rank(L,projection,scale,rho,lower,upper):
    row=np.arange(len(L));t=L.copy();ids=np.empty((len(L),4),'i2')
    for i in range(4):
        a=t.argmax(1);ids[:,i]=a;t[row,a]=-np.inf
    vals=L[row[:,None],ids];ties=-np.diff(vals,axis=1)<=(1.e-10+1.e-12*abs(vals[:,0,None]))
    first=ids[:,0];q=scale[first]
    c=np.clip(projection[row,first]/np.maximum(q**2,1.e-300),lower[first],upper[first])
    d=c/(1.+rho[first]*c)
    d[ties[:,0]]=0.
    ans=ids[:,:3].copy()
    fail=ties[:,2]
    for i in [2,1,0]:
        ans[fail,i]=-1
        if i:fail=fail&ties[:,i-1]
    return np.logaddexp.reduce(vals[:,:3],axis=1),ans,d
def fit(obs,T,base,rho,role,sd,corrected):
    # Standardize to variance one for each difference, two loads considered jointly.
    M=T/(np.sqrt(2)*sd);Y=obs/(np.sqrt(2)*sd)
    if corrected:
        unit=base/np.linalg.norm(base,axis=0)
        M-=np.einsum('ijk,jk->ik',M,unit)[:,None,:]*unit[None,:,:]
        Y-=np.einsum('ijk,jk->ik',Y,unit)[:,None,:]*unit[None,:,:]
    M=M.reshape(len(M),-1);Y=Y.reshape(len(Y),-1)
    b=Y@M.T
    norm=np.linalg.norm(M,axis=1)
    c0=.1/(1.-.1*rho);c1=.25/(1.-.25*rho)
    _,cls,n=np.unique(role,return_counts=True,return_inverse=True)
    lp=-np.log(3.*n[cls])
    if not corrected:
        a0=c0*(b-.5*norm**2*c0);a1=c1*(b-.5*norm**2*c1)
        binrank=rank(lp+np.logaddexp(a0,a1)-np.log(2.),b,norm,rho,c0,c1)
    keep=(c1-c0)*norm>1.e-6
    z=b[:,keep]/norm[keep]
    L=np.empty_like(b)
    l=c0[keep]*norm[keep];u=c1[keep]*norm[keep]
    L[:,keep]=.5*z*z+.5*np.log(2.*np.pi)+log_normal_slice(l-z,u-z)-np.log(u-l)
    if not np.all(keep):
        # A very short interval: integrate in c with Gauss–Legendre quadrature.
        keep0=~keep;v,w=np.polynomial.legendre.leggauss(8)
        q=(c0[keep0]+c1[keep0])/2+(c1[keep0]-c0[keep0])*v[:,None]/2
        L[:,keep0]=np.logaddexp.reduce(np.log(.5*w)[None,:,None]+q*(b[:,None,keep0]-.5*q*norm[keep0]**2),axis=1)
    conrank=rank(L+lp,b,norm,rho,c0,c1)
    return [conrank] if corrected else [binrank,conrank]
