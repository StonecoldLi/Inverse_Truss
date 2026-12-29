"""Portable G100 and G35, calibrated 0/1/2-rod investigation. No torch, solver, or hidden labels required.
Inputs are unwhitened differences of current and healthy mean displacements in micrometres.
"""
from core import *
from multi import *
from scipy.special import erfcx,erf,ndtri_exp,log_ndtr
def input_rows(z,p,sites):
 lookup={}
 for row in rows(p):
  key=int(row['load_node1']),int(row['station1']),row['axis'].strip()
  assert key not in lookup and key[0] in z.spec['load_nodes1'] and abs(float(row['down_kN'])-z.spec['down_kN'][z.spec['load_nodes1'].index(key[0])])<1.e-10
  lookup[key]=float(row['difference_um'])
 arr=[lookup.pop((int(g),int(h),a))for g in z.nodes[z.l]+1 for h in z.nodes[sites]+1 for a in 'XYZ']
 assert not lookup and np.isfinite(arr).all()
 return np.array(arr)/1.e6/z.sd
def single(z,w,y,threshold):
 b=w.T@y;a=w.A;s=np.sqrt(a);l=w.l;h=w.r;length=h-l
 m=np.clip(b/np.maximum(1.e-300,a),l,h)
 u=abs(b-a*m)*((m==l)|(m==h));v=u/(np.sqrt(2)*np.maximum(1.e-150,s));sw=s*length
 edge=erfcx(v)-np.exp(-length*u-.5*sw**2)*erfcx(v+sw/np.sqrt(2))
 mid=erf(s*(m-l)/np.sqrt(2))+erf(s*(h-m)/np.sqrt(2))
 mass=np.sqrt(np.pi/2)*np.where(u>0,edge,mid)/np.maximum(sw,1e-150)
 ix=sw<1.e-3
 if ix.any():
  r,wg=np.polynomial.legendre.leggauss(16);delta=l[ix,None]+length[ix,None]*((r+1)/2)-m[ix,None]
  mass[ix]=np.exp(delta*(b[ix]-a[ix]*m[ix])[:,None]-.5*delta**2*a[ix,None])@(wg/2)
 val=m*(b-.5*m*a)+np.log(mass*z.w)
 ix=np.argsort(-val,kind='stable')[:4];score=float(logsumexp(val[ix[:3]]))
 length=int(np.max((val[ix[:-1]]-val[ix[1:]]>1.e-12)*np.arange(1,4)))
 out=[]
 for i in ix[:length]:
  def quant(q):
   if s[i]<1.e-10:c=l[i]+q*(h[i]-l[i])
   else:
    mu=b[i]/a[i];lo=(l[i]-mu)*s[i];hi=(h[i]-mu)*s[i]
    if lo>0:t=-ndtri_exp(np.logaddexp(log_ndtr(-lo)+np.log1p(-q),log_ndtr(-hi)+np.log(q)))
    else:t=ndtri_exp(np.logaddexp(log_ndtr(lo)+np.log1p(-q),log_ndtr(hi)+np.log(q)))
    c=mu+t/s[i]
   return c/(1+z.rho[i]*c)
  out.append(dict(member1=int(i+1),dhat=m[i]/(1+z.rho[i]*m[i]),conditional95=[quant(.025),quant(.975)],prob_given_one_rod=np.exp(val[i]-logsumexp(val))))
 return dict(score=score,threshold=threshold,alarm=score>threshold,shortlist=out if score>threshold else[])
def solve(z,s,y,cut,extra=False,w=None):
 w=kit(z,s) if w is None else w
 b=w.T@y;d1=np.clip(b/np.maximum(w.A,1.e-25),w.l,w.r)
 v1=d1*(b-.5*w.A*d1)-z.cost[1]
 a1=d1/(1+z.rho*d1)
 i,j=z.pairs.T
 v2,a,b=pairs_cpu(z,w,b[i],b[j],w.X@y,np.arange(len(z.pairs)))
 scores=np.r_[0.,v1,v2-z.cost[2]]
 D=np.vstack((np.zeros((1,2)),np.column_stack((a1,np.zeros_like(a1))),np.column_stack((a,b))))
 order=np.argsort(-scores,kind='stable');best=order[0]
 gap=scores[best]-scores;admit=gap<=np.asarray(cut)[z.card]+1.e-8
 idx=order[admit[order]]
 common=set(v for v in z.catalog[best] if v<z.m)
 for x in idx:common.intersection_update(z.catalog[x])
 def detail(k):
  valid=z.catalog[k]<z.m;ie=z.catalog[k,valid]
  return dict(members1=(ie+1).tolist(),node_pairs1=(z.c[ie]+1).tolist(),dhat=D[k,valid].tolist(),
       score=scores[k],gap=gap[k],allowance=cut[z.card[k]],retained=bool(admit[k]))
 out=dict(alarm=not admit[0],best=detail(best),size=len(idx),retained=[detail(j)for j in idx])
 out['common_update']=[dict(member1=int(i+1),dhat=D[best,h],EA_before_N=z.E[i]*z.A[i],EA_updated_N=z.E[i]*z.A[i]*(1-D[best,h]))
        for h,i in enumerate(z.catalog[best])if i in common]
 out['status']='仅提议修正共有杆，仍需复核' if common else '暂缓修正'
 if not extra:
  top=order[:10];wgt=np.exp(scores[top]-scores[best]);wgt/=wgt.sum()
  cand=z.unseen
  pred=response(z,z.catalog[top],D[top],cand).reshape(len(top),z.q,len(cand),3)
  avg=np.einsum('i,iqsd->qsd',wgt,pred)
  gain=(wgt[:,None,None,None]*(pred-avg[None])**2).sum((0,1,3))
  st=cand[int(np.argmax(gain))]
  out['request_station1']=int(z.nodes[st]+1);out['predicted_variance']=gain.max()
 return out
def execute(first,second=None,cal=None,g=100):
 assert g in (35,100)
 z=basis(frozen(g,'lean'))
 if g==100:assert z.spec['stations1']==[11,15] and z.spec['load_nodes1']==[5,10,13,14]
 folder='输入'if g==100 else'网架输入'
 cal=J(ROOT/f'示例/{folder}/校准.json')if cal is None else cal
 assert cal['layout']==z.spec and cal['input_hash']==digest(ROOT/f'input/G{g}.npz')
 y=input_rows(z,first,z.s)
 o=dict(layout=z.spec,scope='仿真，同载健康基准，零至两根杆，独立误差，未计工况干扰',before=solve(z,z.s,y,cal['initial']),
        if_single=single(z,kit(z,z.s),y,cal['single']))
 from confidence import intervals
 from enclose import shared
 o['initial_severity']=intervals(z,y,o['before'])
 o['bounded_before']=shared(z,y,o['before'])
 if second:
  st=np.searchsorted(z.nodes,o['before']['request_station1']-1)
  a=input_rows(z,second,[st])
  yy=np.c_[y.reshape(z.q,-1),a.reshape(z.q,-1)].ravel()
  o['after']=solve(z,np.r_[z.s,st],yy,cal['active'],True)
  o['updated_severity']=intervals(z,y,o['after'],st,a)
  o['bounded_after']=shared(z,y,o['after'],st,a)
  from scipy.stats import chi2
  x=o['after']['best'];idx=np.full((1,2),z.m,int);loss=np.zeros((1,2));count=len(x['members1'])
  idx[0,:count]=np.asarray(x['members1'],int)-1;loss[0,:count]=x['dhat']
  r=yy-response(z,idx,loss,np.r_[z.s,st])[0];cap=chi2.ppf(.995,len(yy));flag=bool(r@r>cap)
  o['residual_check']=dict(squared=float(r@r),limit=float(cap),mismatch=flag,verified_in_C1e=(g==100),note='G100 另做过三杆压力试验。G35 为辅助诊断。未超限仍可能有其他损伤。',proposal=[] if flag else o['bounded_after']['proposal'])
 return o
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser()
 parser.add_argument('--g',type=int,choices=[35,100],default=100);parser.add_argument('first',type=Path);parser.add_argument('--additional',type=Path);parser.add_argument('--output',type=Path,required=True)
 args=parser.parse_args()
 if args.output.exists():raise FileExistsError('Please use a new output path.')
 result=execute(args.first,args.additional,g=args.g);dum(args.output,result)
 print('Requested station',result['before']['request_station1'],'status',result.get('after',result['before'])['status'])

