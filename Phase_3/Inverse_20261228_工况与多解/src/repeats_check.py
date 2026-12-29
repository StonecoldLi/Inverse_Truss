"""Independent checks of eight and sixteen frame mean-difference models including correlated bursts."""
from conditions import *
def verify_burst(d):
 r=d['r'];eta=d['eta'];sd=d['frame_sd'];z=setting(d)
 A=sd*np.column_stack((np.full(r,np.sqrt(eta)),np.eye(r)*np.sqrt(1-eta)))
 m=A.mean(0);std=np.linalg.norm(m)*np.sqrt(2)
 C=A@A.T;cov_err=abs(C-sd**2*((1-eta)*np.eye(r)+eta)).max()
 assert cov_err<1.e-11 and abs(std-z.delta*1.e6)<1.e-11
 # Direct frame noise and projected equivalent use exactly the same latent draws.
 n=20000;g=rng(143,d['g'],r,int(eta>0.))
 b=g.standard_normal((n,2,r+1))
 raw=(b@A.T)
 observed=raw.mean(2)
 delta=observed[:,1]-observed[:,0]
 projected=((b[:,1]-b[:,0])@(m/np.linalg.norm(m)))/math.sqrt(2)
 mx=abs(delta/std-projected).max()
 C0=np.corrcoef(raw[:,0],rowvar=False)
 assert mx<1.e-10
 vals=dict(key=d['key'],g=d['g'],r=r,eta=eta,n=n,mean_diff_sd_um=std,eff_r=r/(1+(r-1)*eta),observed_sd_um=delta.std(ddof=1),
           avg_corr=(C0.sum()-r)/(r*(r-1)),cov_diff=cov_err,white_difference=mx)
 return vals
if __name__=='__main__':
 results=[]
 for tag in ('B5','B6','B7'):
  seen=set()
  for d in J(L/(tag+'.json'))['designs']:
   k=d['g'],d['r'],d['eta']
   if k in seen:continue
   seen.add(k);results.append(verify_burst(d))
 tab(K/'重复帧等效核验.csv',results)
 print(len(results),max(v['white_difference']for v in results))
