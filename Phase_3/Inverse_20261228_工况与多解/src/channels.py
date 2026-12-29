"""One list of individual measurement coordinates across all loads (A9, A11 or A12)."""
from core import *
def templates(m,d):
 ns=np.array(d['channel_nodes1'],int)-1
 ll=np.array(d['load_nodes1'],int)-1;sel=np.searchsorted(m.nodes,ns)
 assert np.array_equal(m.nodes[sel],ns)
 assert (np.unique(ns)+1).tolist()==d['stations1']
 l=np.searchsorted(m.nodes,ll);assert np.array_equal(m.nodes[l],ll)
 axes=np.array(['XYZ'.index(i)for i in d['channel_axes']])
 ix=m.xyz[sel,axes];assert len(set(ix))==len(ix)==len(axes)
 u=m.V[ix]*1.e6*np.sqrt(d['r']/2)/d['sigma']
 n=m.N1[l]*np.asarray(d['down_kN'])[:,None]
 return (n[:,None,:]*u[None,:,:]).reshape(-1,len(m.w)).T.copy()
