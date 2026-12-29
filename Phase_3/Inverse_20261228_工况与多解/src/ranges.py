"""B33: signed response envelopes for the fixed reference and unknown single loss.
No observation streams, selected labels, or success rates are used to calculate these quantities.
"""
from core import *
from b15 import setup
from fractions import Fraction

def layouts():
 all0={}
 for tag in ['B21','B22','B23','B24','B25','B26','B27','B28','B32']:
  w=4 if tag in ['B21','B22','B23'] else 1
  for d in J(L/(tag+'.json'))['designs']:
   assert d['axes']=='XYZ' and d['P_kN']==9.95 and set(d['down_kN'])=={9.95}
   assert len(set(d['load_nodes1']+d['stations1']))==d['k']+d['p'] and d['k']>=2
   all0.setdefault((d['g'],w),[]).append(d)
 assert len(set(d['key'] for v in all0.values()for d in v))==sum(map(len,all0.values()))==85
 return all0

def slot(d):
 k=d['k']
 return [(j,abs(Fraction(2*t-k+1,k-1)))for t,j in enumerate(d['load_nodes1'])]
def slots(plans):
 return sorted({x for d in plans for x in slot(d)})
def outputs(m,w):
 z=setup(m)
 v,f=direct(m,forces(m,np.arange(m.Nsite),9.95))
 U=np.hstack([v,z.U]);N=np.hstack([f,z.N])
 # Change in all rod forces due to the perturbing pair and the loss in that rod.
 pair=z.Q*z.w[:,None]/z.w[None,:]
 def stack(u,n):
  return np.vstack([u*1.e3,n*1.e-6/m.A[:,None],(m.Bfull[:,m.fixed].T@n)*.001])
 Y=stack(U,N);D0=stack(m.V,pair)*(.25/(1.-.25*m.rho))
 return Y,D0,N

def compute(m,w,plans):
 items=slots(plans)
 Dlk={int(x)+1:i for i,x in enumerate(m.nodes)}
 jloads=[Dlk[x[0]]for x in items];tau=np.array([float(x[1])for x in items])
 # The same vertical load at the same absolute normalized time has the same box.
 z0,c0,n0=outputs(m,w)
 keep=jloads+list(range(m.Nsite,z0.shape[1]))
 y0=z0[:,keep].copy(order='C');n=n0[:,keep];k=len(items);base=y0[:,:k]
 lower=np.full_like(base,np.inf);upper=np.full_like(base,-np.inf)
 lo_id=np.zeros_like(base,dtype=np.int16);hi_id=lo_id.copy()
 for j in range(-1,m.m):
  y=y0 if j<0 else y0+c0[:,[j]]*n[j]
  a=y[:,:k];z=np.abs(y[:,k:])
  dz=z[:,2:].max(1)if w==1 else z[:,2:].sum(1)
  extra=np.outer(z[:,0],1.25+.35*tau)+(.65*z[:,1]+100.*dz)[:,None]
  r=np.abs(a)*.005+extra
  h=a+r;t=a-r
  hi_id[h>upper]=j+1;lo_id[t<lower]=j+1
  np.minimum(lower,t,out=lower);np.maximum(upper,h,out=upper)
 assert np.all(lower<=base+1.e-10)and np.all(upper>=base-1.e-10)
 cache=R/'ranges';cache.mkdir(exist_ok=True)
 np.savez(cache/f'G{m.g}_Z{w}.npz',lo=lower,hi=upper,healthy=base,lid=lo_id,hid=hi_id)
 return NS(m=m,Y=z0,c=c0,n=n0,s=items,base=base,lower=lower,upper=upper,lid=lo_id,hid=hi_id,w=w)

def describe(z,d):
 m=z.m;k=d['k'];q=np.array([z.s.index(i)for i in slot(d)]);nodes=d['load_nodes1']
 a,b=findrows(m,indices(m,d)[0],'XYZ'),m.z[indices(m,d)[1]]
 nf=len(m.free);end=nf+m.m;cc=np.arange(nf,end)
 cv=np.flatnonzero(m.fixed%3==2)+end;ch=np.flatnonzero(m.fixed%3!=2)+end
 assert len(cv)>=z.w
 lo=z.lower[:,q];hi=z.upper[:,q];nom=z.base[:,q];diff=np.maximum(hi-nom,nom-lo)
 mag=np.maximum(np.abs(lo),np.abs(hi))
 zero=np.arange(k)
 peak_d=-lo[b,zero];low_d=-hi[b,zero]
 pos=np.maximum(hi.max(1),0.);neg=np.minimum(lo.min(1),0.)
 info=dict(key=d['key'],g=m.g,active=z.w,k=k,p=d['p'])
 summary=dict(**info,max_abs_u_mm=max(.1,mag[:nf].max()),max_abs_stress_MPa=mag[cc].max(),
  actuator_down_min_mm=low_d.min(),actuator_down_max_mm=peak_d.max(),station_abs_mm=mag[a].max(),
  station_delta_mm=diff[a].max(),station_span_mm=(pos[a]-neg[a]).max(),nominal_min_Rz_kN=nom[cv].min(),
  nominal_max_Rz_kN=nom[cv].max(),min_Rz_kN=lo[cv].min(),max_Rz_kN=hi[cv].max(),max_abs_Rxy_kN=mag[ch].max(),
  negative_nominal_slots=int(np.count_nonzero(nom[cv].min(0)<-1.e-9)),negative_slots=int(np.count_nonzero(lo[cv].min(0)<-1.e-9)))
 assert summary['max_abs_stress_MPa']<=80 and summary['max_abs_u_mm']<=8
 def name(i):
  if nf<=i<end:return 'member',int(i-nf+1),'axial','MPa'
  isfree=i<nf;g=int(m.free[i] if isfree else m.fixed[i-end])
  return ('station' if isfree else 'reaction'),g//3+1,'XYZ'[g%3],('mm' if isfree else 'kN')
 chns=[];witness=[]
 for i in np.r_[a,cv,ch]:
  j0,j1=int(lo[i].argmin()),int(hi[i].argmax())
  group,node1,axis,unit=name(i)
  chns.append(dict(**info,output=group,node1=node1,axis=axis,unit=unit,nominal_min=nom[i].min(),nominal_max=nom[i].max(),
   min_value=lo[i,j0],max_value=hi[i,j1],span_with_zero=pos[i]-neg[i],max_abs_change=diff[i].max(),
   low_slot1=j0+1,low_member1=z.lid[i,q[j0]],high_slot1=j1+1,high_member1=z.hid[i,q[j1]]))
 act=[dict(**info,slot1=t+1,load1=nodes[t],nominal_down_mm=-nom[b[t],t],down_min_mm=low_d[t],down_max_mm=peak_d[t],
    max_abs_u_mm=max(.10,mag[:nf,t].max()),max_abs_stress_MPa=mag[cc,t].max(),station_abs_mm=mag[a,t].max(),
    station_delta_mm=diff[a,t].max(),nominal_min_Rz_kN=nom[cv,t].min(),min_Rz_kN=lo[cv,t].min(),max_Rz_kN=hi[cv,t].max(),
    max_abs_Rxy_kN=mag[ch,t].max())for t in range(k)]
 def record(metric,i,t,side):
  idx=q[t];r1=int((z.hid if side==1 else z.lid)[i,idx])
  y=z.Y[i].copy()
  if r1:y+=z.c[i,r1-1]*z.n[r1-1]
  group,node1,axis,unit=name(i)
  def sign(x):return 1 if x>=0 else -1
  j=int(np.searchsorted(m.nodes,nodes[t]-1));assert m.nodes[j]==nodes[t]-1
  tau=(2*t-k+1)/(k-1)
  co=y[m.Nsite:];v=co[2:];shifts=np.zeros(len(v))
  if z.w==1:
   place=np.argmax(abs(v));shifts[place]=100*sign(v[place])*side
  else:shifts[:]=100*np.where(v>=0,side,-side)
  T0=1.25*sign(co[0])*side;G=.65*sign(co[1])*side;Ta=.35*sign(tau*co[0])*side
  df=.50*side*sign(y[j])
  val=y[j]*(1.+df*.01)+co[0]*(T0+Ta*tau)+co[1]*G+v@shifts
  expected=(hi if side==1 else lo)[i,t]
  assert abs(expected-val)<1.e-7
  witness.append(dict(**info,metric=metric,slot1=t+1,load1=nodes[t],member1=r1,loss=.25 if r1 else 0.,
    force_error_pct=df,T0_K=T0,Tg_K=G,Ta_K=Ta,supports1=' '.join(map(str,m.fixed[m.fixed%3==2]//3+1)),
    dz_um=' '.join(map(str,shifts.astype(int))),output=group if metric!='structure'else'free',node_or_bar1=node1,axis=axis,unit=unit,
    nominal_value=nom[i,t],signed_value=expected,change=expected-nom[i,t]))
 for metric,idxs,array in [('structure',np.arange(nf),mag),('stress',cc,mag),('station',a,mag),('difference',a,diff),
     ('min_vertical',cv,-lo),('max_vertical',cv,hi),('horizontal',ch,mag)]:
  r,t=np.unravel_index(array[idxs].argmax(),(len(idxs),k));i=idxs[r]
  u=nom[i,t]if metric=='difference'else 0.
  side={'min_vertical':-1,'max_vertical':1}.get(metric,1 if hi[i,t]-u>u-lo[i,t]else -1)
  record(metric,int(i),int(t),side)
 for metric,t,side in [('max_down',peak_d.argmax(),-1),('min_down',low_d.argmin(),1)]:record(metric,int(b[t]),int(t),side)
 return summary,chns,act,witness

def all_nodes(z):
 m=z.m;nv=m.Nsite;sel=len(m.free)+m.m+np.where(m.fixed%3==2)[0]
 nom=z.Y[sel,:nv];tight=nom.copy();wide=nom.copy();loss=nom.copy()
 for j in range(-1,m.m):
  x=z.Y[sel] if j<0 else z.Y[sel]+np.outer(z.c[sel,j],z.n[j])
  a=x[:,:nv];u=np.abs(x[:,nv:]);Z=u[:,2:];guard=100*(Z.max(1)if z.w==1 else Z.sum(1))
  base=a-.005*abs(a)-(.65*u[:,1]+guard)[:,None]
  np.minimum(loss,a,out=loss)
  np.minimum(tight,base-1.25*u[:,[0]],out=tight)
  np.minimum(wide,base-1.60*u[:,[0]],out=wide)
 assert abs(nom.sum(0)-9.95).max()<1.e-7
 out=[]
 for j,node in enumerate(m.nodes+1):
  y=dict(g=m.g,active=z.w,load1=node)
  for tag,v in [('nominal',nom),('loss_only',loss),('mid',tight),('any',wide)]:
   y[tag+'_min_kN']=v[:,j].min();y[tag+'_ok']=int(v[:,j].min()>=-1.e-9)
  out.append(y)
 print(m.g,z.w,'all locations nonnegative',*(sum(r[tag+'_ok']for r in out)for tag in ('nominal','loss_only','mid','any')),flush=True)
 return out

def run():
 all0=[];o=[];c=[];s=[];q=[];start=time.perf_counter()
 for (g,w),plans in sorted(layouts().items()):
  m=model(g);z=compute(m,w,plans);all0+=all_nodes(z)
  for d in plans:
   a,b,f,h=describe(z,d);o.append(a);c+=b;s+=f;q+=h
  print(g,w,len(plans),len(z.s),len(s),round(time.perf_counter()-start,2),flush=True)
 tab(T/'B33_nodes.csv',all0);tab(T/'B33.csv',o);tab(T/'B33_channels.csv',c);tab(T/'B33_loads.csv',s);tab(T/'B33_endpoints.csv',q)
 print(len(o),len(c),len(s),len(q))
if __name__=='__main__':run()
