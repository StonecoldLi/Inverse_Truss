"""Freeze a separate worked frame example. Run as python src/sitecase.py run/site NEW_DIRECTORY."""
from siteplan import *
from pathlib import Path
import shutil
def worked(root,output):
 p=J(root/'design.json');cfg=p['assumptions'];assert cfg==J(L/'site.json')
 results=J(root/'tests.json')
 checkdir(root/'frozen',results['actions'])
 output.mkdir(exist_ok=False,parents=True)
 for f in root.iterdir():
  if f.is_file():shutil.copyfile(f,output/f.name)
 choice=sorted(results['passed'],key=lambda k:(p['designs'][k]['p'],p['designs'][k]['k']))
 if not choice:return
 key=choice[0];z=working(p['designs'][key],cfg);a=z.M;d=z.d
 gen=rng(955,cfg['stream'],7)
 u=np.zeros(z.k);u[:z.q]=gen.choice([-.30,.40],size=z.q);u[z.q:z.q+2]=[.88,-.4];u[z.q+2]=-60.;u[-1]=.2
 I=[36];loss=[.175]
 temp=z.temp[:,0,None]*(u[z.q]+z.a*u[-1])+z.temp[:,1,None]*u[z.q+1]
 Z=np.zeros((len(a.fixed),z.q));Z[z.iz]=u[z.q+2:-1,None]*1.e-6
 F=forces(a,z.l,d['down_kN'])
 U0=direct(a,F)[0]
 U1=direct(a,F*(1.+.01*u[:z.q]),I,loss,temp,Z)[0]
 n=z.N0[I[0]]+z.Jx[I[0]]@u;v=loss[0]/(1.-a.rho[I[0]]*loss[0])
 predicted=z.A@u+(v*n[:,None]*z.V[I[0]]).ravel()
 error=abs(predicted-(U1-U0)[z.p].T.ravel()/z.delta).max();assert error<1.e-6
 data=J(root/(key+'_template.json'));data['records']=dict(zip(z.names,u+z.tau*gen.standard_normal(z.k)))
 obsrows=[];s=cfg['sigma_um'];rho=cfg['eta']
 for t,arr in [('healthy',U0),('current',U1)]:
  for j,pt in enumerate(d['load_nodes1']):
   for b,node in enumerate(d['stations1']):
    for i,axis in enumerate(d['axes']):
     ref=arr[z.p[b*len(d['axes'])+i],j]*1.e6
     y=ref+s*(math.sqrt(rho)*gen.normal()+math.sqrt(1.-rho)*gen.normal(size=d['r']))
     for q0,x in enumerate(y):
      obsrows.append(dict(load_node1=pt,down_kN=d['down_kN'][j],station1=node,axis=axis,state=t,repeat1=q0+1,value_um=x))
 tab(output/'frames.csv',obsrows);dum(output/'config.json',data)
 raw=read_csv(J(output/'config.json'),output/'frames.csv')
 ans=execute(output,key,raw)
 dum(output/'estimate.json',ans)
 dum(output/'truth_after.json',dict(simulated=True,member1=37,loss=loss[0],parameters=dict(zip(z.names,u)),max_standardized_gap=error))
 print(key,ans['alarm'],[v['member1']for v in ans['shortlist']],ans['refit_d'],ans['auxiliary_flags'],error)
if __name__=='__main__':worked(Path(sys.argv[1]),Path(sys.argv[2]))
