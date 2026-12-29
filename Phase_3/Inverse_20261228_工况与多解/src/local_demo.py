"""Simulated, independent web-to-joint examples. Physical generation uses full equilibrium.
Only post_hoc() reads the actual modification after a model has been produced.
"""
from local_joint import *
from forecast import run as forecast
from ccases import heldout
def cases(z,kind,i,d,side,seed):
 u=forces(z,z.l,z.spec['down_kN']);U0,N=direct(z,u)
 U1,N1=direct(z,u,[i],[d])
 gen=rng(2402,z.g,seed)
 y=(U1-U0)[z.xyz[z.s]].transpose(2,0,1)*1e6
 y+=gen.standard_normal(y.shape)*z.sd*1e6
 e=(N1-N)*(1e6/(z.E*z.A))[:,None]
 L=np.zeros((z.m,2,z.q))
 if kind=='connection':L[i,side]=N1[i]*d/(z.k[i]*(1.-d))*1e6
 elif kind=='body':e[i]=(N1[i]/(1.-d)-N[i])*1e6/(z.E[i]*z.A[i])
 else:raise ValueError()
 strain=e+gen.standard_normal(e.shape)*2.5
 u=gen.standard_normal(L.shape)*(1.25/np.sqrt(2))
 v=gen.standard_normal(L.shape)*(1.25/np.sqrt(2))
 return y,strain,L,u,v
def inputs(z,obs,mode):
 y,strain,L,u,v=obs
 base=templateEB(z.g,mode);base['delta_um']=y.tolist()
 request=localinfer(base)
 import copy
 data=copy.deepcopy(request['next_input'])
 entries=data['local'];j=np.array(entries['members1'])-1
 if 'strain_ue'in entries:entries['strain_ue']=strain[j].tolist()
 uses,k,r,s=MODES[mode]
 if k:
  noise=u if r==4 else (u+v)/2
  entries['slip_um']=(L[j,:,:]+noise[j,:,:]*(s/1.25))[:,:k].tolist()
 return [base,request,data,localinfer(data)]
def post_hoc(z,folder,ref,solutions,keys):
 i=ref['member1']-1;h=heldout(z)
 U,N=direct(z,h.F,[i],[ref['d']])
 log=[]
 for name,(u,n)in solutions.items():
  disp=(u-U)[z.z]*1.e6;force=np.take_along_axis(n-N,keys,axis=0)
  for k in range(3):
   log.append(dict(model=name,load=k+1,rmse_vert_um=np.sqrt(np.mean(disp[:,k]**2)),rmse_key_N=np.sqrt(np.mean(force[:,k]**2))))
 tab(folder/'06_事后换载.csv',log)
def main():
 root=D/'示例/接头复测'
 for g,i in [(100,37),(35,145)]:
  z=settingEB(g)
  for kind,side in [('body',0),('connection',1)]:
   obs=cases(z,kind,i-1,.175,side,0)
   ref=dict(g=g,member1=i,d=.175,kind=kind,slip_node1=int(z.c[i-1,side]+1)if kind=='connection'else None)
   for mode in ('A','B','C','E') if g==100 else ('B','C'):
    vals=inputs(z,obs,mode)
    folder=root/f'G{g}_{kind}_{mode}'
    folder.mkdir(exist_ok=True,parents=True)
    for k,x in zip(('01_位移','02_申请','03_补测','04_推断'),vals):dum(folder/(k+'.json'),x)
    print(folder.name,vals[1]['requested_members1'],vals[-1].get('estimate',{}).get('kind'),vals[-1].get('proposal'))
    if mode==('B'if g==100 else'C'):
     where=folder/'换载'
     if not where.exists():s,q=forecast(where,case=folder/'03_补测.json');post_hoc(z,folder,ref,s,q)
    dum(folder/'05_事后核对.json',ref)
if __name__=='__main__':main()
