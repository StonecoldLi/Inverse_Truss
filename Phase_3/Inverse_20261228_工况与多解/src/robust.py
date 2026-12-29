"""Utility functions for B14. All decisions are fixed functions of the paired means and the auxiliary differences."""
from conditions import *
from copy import copy
def choose_support(x):
 # Nominal model permits at most one changed support. A change of 20 um is 10 standard deviations.
 u=abs(x[:,10:14]);return np.where(u.max(1)>10.,u.argmax(1)+1,0)
def active_basis(z,j):
 assert z.k==15 and z.q==8 and z.nz==4
 if j==-1:return z
 a=copy(z);a.A=z.A.copy();a.Jx=z.Jx.copy()
 inactive=np.arange(10,14)[np.arange(1,5)!=j]
 a.A[:,inactive]=0.;a.Jx[:,:,inactive]=0.
 return a
def adjusted(score,norm,lambda0,center):
 return score+lambda0*np.maximum(0.,center-norm)
def weigh(c):
 return c['frame_sd']*math.sqrt(1+7*c['eta'])
def sensor_positions(k0,order=None):
 src=pick(J(L/'B12.json')['designs'],key=f'B12_{k0:03}')
 if order is not None:src['load_nodes1']=[src['load_nodes1'][i]for i in order]
 d=dict(src);d.update(frame_sd=1.375,sigma=1.375*math.sqrt(1.7),noise_width=9,eta=.10)
 return d
def noise_at(logstep):
 return 1.25*math.exp(logstep*math.log(1.375*math.sqrt(1.7)/1.25))
