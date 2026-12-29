"""Cross-check the B19 decisions and equilibrium on the C(S) combinations of support translations."""
from supports import *
from invert import invert,schema
from interface_audit import data_for
from scipy.stats import binom
def main():
 cfg=J(L/'B19.json');folder=R/'observed/B19';seal=J(K/'B19_动作摘要.json')
 assert digest(L/'B19.json')==seal['plan']
 checkdir(folder,seal['actions'])
 tail=.05/(2*cfg['M']);rates=rows(T/'B19_details.csv')
 audit=[];error=[]
 for d in cfg['designs']:
  z=setting(d);z.noise_width=9;key=d['key']
  f=vars(npz(folder/(key+'.npz')))
  for sc in cfg['conditions']:
   row=pick(rates,key=key,scenario=sc)
   a,b=int(row['fa']),int(row['hits'])
   e=max(abs(binom.sf(b-1,cfg['n2'],float(row['lo']))/tail-1),abs(binom.cdf(a,cfg['n1'],float(row['ahi']))/tail-1))
   if b==0:e=abs(binom.cdf(a,cfg['n1'],float(row['ahi']))/tail-1)
   if a==cfg['n1']:e=abs(binom.sf(b-1,cfg['n2'],float(row['lo']))/tail-1)if b>0 else 0.
   assert e<1.e-6,e
   y0=None
   for phase in (1,2):
    sample=simulate(z,cfg,sc,phase)
    Y,A=next(obs(z,sample,cfg['pop'],phase,3))
    for j,(y,aux)in enumerate(zip(Y,A)):
     r=invert(data_for(d,y,aux));truth=f[sc+('_H'if phase==1 else'_D')][j]
     u=abs(r['score']-truth)
     assert u<1.e-6 and r['alarm']==(truth>f['threshold']),(key,sc,j,u)
     if phase==2:
      want=[int(i)for i in f[sc+'_list'][j] if i]if r['alarm']else[]
      assert sorted(want)==sorted(i['member1']for i in r['shortlist'])
      assert control(f[sc+'_set'][j])==[z.names.index(a)for a in r['active_support_records']]
     audit.append(dict(key=key,scenario=sc,phase=phase,row0=j,score_diff=u,matched=1,tail_difference=e))
     if d['rule']=='original'and j==0:
      # Recover the physical signal with direct global equilibrium, free of readout noise.
      phi=sample.phi[j];m=z.M;ix=[int(sample.i[j])];loss=[sample.d[j]]
      disp=np.zeros((len(m.fixed),z.q));disp[z.iz]=phi[10:14,None]*1.e-6
      thermal=z.temp[:,0,None]*(phi[8]+z.a*phi[-1])+z.temp[:,1,None]*phi[9]
      U,N=direct(m,forces(m,z.l,d['down_kN'])*(1.+.01*phi[:8]),ix,loss,thermal,disp)
      ni=z.N0[ix[0]]+z.Jx[ix[0]]@phi;c=loss[0]/(1.-loss[0]*m.rho[ix[0]])
      calc=z.A@phi+(c*ni[:,None]*z.V[ix[0]]).ravel()
      v=np.max(abs((U-z.U0)[z.p].T.ravel()/z.delta-calc))
      assert v<1.e-7
      error.append(dict(key=key,scenario=sc,phase=phase,standardized_error=v))
 print('checked',len(audit),max(a['score_diff']for a in audit),len(error),max(a['standardized_error']for a in error))
 tab(K/'B19_接口复算.csv',audit);tab(K/'B19_平衡复算.csv',error)
if __name__=='__main__':main()
