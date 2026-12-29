"""Create a paired example with moments from direct equilibrium, then call stand-alone inference and forecast.
Full exercise uses neither EC nor ED calibration or test streams.
"""
from joint_aux import *
from pair_checks import full
from forecast import run as forecast
from multi import basis
from local_demo import post_hoc
from copy import deepcopy
def example(label,z,measure,first,request,next1,answer,truth,do_forecast):
 root=D/'示例'/('工况与接头'if label.startswith('ED')else'接头复测')/label
 root.mkdir(exist_ok=True,parents=True)
 for k,x in zip(('01_位移','02_申请','03_补测','04_推断'),[first,request,next1,answer]):dum(root/(k+'.json'),x)
 assert answer['stage']=='complete'
 where=root/'换载'
 if do_forecast and not where.exists():
  a,b=forecast(where,case=root/'03_补测.json')
  post_hoc(z,root,truth,a,b)
 dum(root/'05_事后核对.json',truth)
 print(root.name,request['requested_members1'],answer.get('estimate',{}).get('kind'),answer['proposal'])
def ec():
 for g,i,r in ((100,36,1),(35,144,5)):
  z=settingEB(g);a=templateEB(g,'R'+str(r));d=.175
  f=forces(z,z.l,z.spec['down_kN']);U,N=direct(z,f,[i],[d]);U0,_=direct(z,f)
  gen=rng(2440,g)
  delta=(U-U0)[z.xyz[z.s]].transpose(2,0,1)*1e6
  a['delta_um']=(delta+gen.standard_normal(delta.shape)*(z.sd*1e6)).tolist()
  request=localinfer(a);j=np.array(request['requested_members1'])-1
  errors=gen.standard_normal((3,2,8))*1.25*np.sqrt(2/r)
  for kind in ('body','connection'):
   s=errors.copy()
   if kind=='connection':s[j==i,1]+=N[i]*1.e6*d/(z.k[i]*(1-d))
   t=deepcopy(request['next_input']);t['local']['slip_um']=s.tolist()
   answer=localinfer(t)
   truth=dict(g=g,member1=i+1,d=d,kind=kind,slip_node1=int(z.c[i,1]+1)if kind=='connection'else None)
   example(f'G{g}_{kind}_R{r}',z,g,a,request,t,answer,truth,True)
def ed():
 p=J(L/'ED.json')
 for design in p['designs']:
  key=design['key'];M=basis(design);z=setED(design)
  phi=np.r_[[.32,-.48,.14,.27,-.33,.43,-.22,-.28],.45,-.27,[78.,-61.,38.,-26.],.16]
  F,T,S=full(z,phi)
  gen=rng(2441,100)
  noise=gen.standard_normal((8,9,3))[:,:len(z.s)]*z.delta*1.e6
  aux=phi+z.tau*gen.standard_normal(z.k)
  N0=gen.standard_normal((3,2,8));N1=gen.standard_normal((8,3,2,8)).cumsum(0)
  for kind in (['body','connection','healthy'] if key=='P4'else ['body','connection']):
   i=36;d=.175 if kind!='healthy'else 0.
   u,n=direct(M,F,[i],[d],T,S)
   y=(u-z.U0)[z.p].T.reshape(noise.shape)*1e6+noise
   for r in {'P2':[8],'P3':[1,8],'X3':[1,4,8],'P4':[1]}[key]:
    a=templateED(key,r);a['delta_um']=y.tolist();a['aux']=dict(zip(z.names,aux.tolist()))
    request=inferED(a);j=np.array(request['requested_members1'])-1
    slip=1.375*np.sqrt(2)*(np.sqrt(.1)*N0+np.sqrt(.9)*N1[r-1]/r)
    if kind=='connection':slip[j==i,1]+=n[i]*1.e6*d/(M.k[i]*(1.-d))
    t=deepcopy(request['next_input']);t['local']['slip_um']=slip.tolist()
    answer=inferED(t)
    truth=dict(g=100,member1=i+1 if d else None,d=d,kind=kind,slip_node1=int(M.c[i,1]+1)if kind=='connection'else None,phi=dict(zip(z.names,phi.tolist())))
    example(f'ED_{key}_{r}_{kind}',M,key,a,request,t,answer,truth,(key=='X3'or (key=='P4'and r==1))and d>0.)
if __name__=='__main__':
 if '--ec'in sys.argv:ec()
 else:ed()
