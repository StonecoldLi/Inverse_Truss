"""Independent ranking convention used by all portable inference for integrated weights."""
import numpy as np
def breaks(x):
 return x[...,:3]-x[...,1:]>1.e-8
def thin(z,idx):
 cut=breaks(z)
 n=np.max(cut*np.arange(1,4),axis=1)
 return np.where(np.arange(3)<n[:,None],idx[:,:3]+1,0),np.where(cut[:,0],idx[:,0]+1,0)
