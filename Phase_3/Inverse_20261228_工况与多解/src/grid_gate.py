"""Grid response model with a prespecified screen using independent records only."""
from copy import copy
import numpy as np
def active(a,b):
 # Records for eight separate forces are always retained. Four or more support channels may be present.
 h=a.q
 w=np.abs(b[:,h+2:-1]);assert w.shape[1]==a.nz
 chosen=np.where(w.max(1)>10.,1+w.argmax(1),0)
 tmax=(np.abs(b[:,[h,h+1,-1]])/a.tau[[h,h+1,-1]]).max(1)
 return chosen+(a.nz+1)*(tmax>=3.)
def diagnose(a,b):
 # Group-level anomaly flags from independent records only. No use of structural responses or labels.
 from scipy.stats import chi2
 h=a.q
 f=((b[:,:h]/a.tau[:h])**2).sum(1)>chi2.isf(.0001,h)
 t=((b[:,[h,h+1,-1]]/a.tau[[h,h+1,-1]])**2).sum(1)>4.2**2
 y=np.abs(b[:,h+2:-1])
 s=np.where(y.max(1)>10.,y.argmax(1)+1,0)
 return f,t,s
def codes(a,b):
 f,t,s=diagnose(a,b)
 return s+(a.nz+1)*t
def filtered(a,code):
 v=copy(a);h=a.q
 use,j=divmod(int(code),a.nz+1)
 if use not in [0,1]:raise ValueError(code)
 off=[i+h+2 for i in range(a.nz)if i+1!=j]
 if not use:off+=[h,h+1,a.k-1]
 v.Jx=a.Jx.copy();v.A=a.A.copy();v.Jx[:,:,off]=0.;v.A[:,off]=0.
 v.inactive=off
 return v
