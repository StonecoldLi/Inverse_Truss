from identify import *
from ccases import counts,cases,heldout,predictions
def tabobs(z,y,ix,path):
 vals=y.reshape(z.q,len(ix),3)*z.sd*1.e6
 data=[dict(load_node1=z.nodes[pt]+1,down_kN=z.spec['down_kN'][j],station1=z.nodes[st]+1,axis='XYZ'[b],difference_um=vals[j,h,b])
    for j,pt in enumerate(z.l) for h,st in enumerate(ix) for b in range(3)]
 tab(path,data)
def solve_held(z,I,d,h):
 u,n=predictions(z,h,I[None],d[None])
 s=I<z.m;U,N=direct(z,h.F,I[s],d[s])
 errU=np.max(abs((U-h.U)[z.z]*1.e6-u[0]))
 errN=np.max(abs(np.take_along_axis(N-h.N,h.keys,axis=0)-n[0]))
 assert errU<1.e-6 and errN<1.e-5
 return u[0],n[0]
def create():
 z=basis(frozen(100,'lean'));h=heldout(z)
 a=npz(R/'C1_G100_outcomes.npz');t=cases(z,counts(),'test')
 v=(a.initial_typ==2)&a.initial_alarm&(~a.initial_shared_written)&a.active_shared_full&(a.active_size==1)&(~a.repeat_shared_full)&(~a.fixed_shared_full)&(a.initial_size<=10)
 print('selection',v.sum())
 row=np.flatnonzero(v)[0]
 example=D/'示例';inp=example/'输入';truth=example/'核对';result=example/'反演'
 for p in (inp,truth,result):p.mkdir(parents=True,exist_ok=True)
 cal=J(R/'observed/C1/G100_cuts.json')
 y=npz(R/'observed/C1/G100_test_Y.npz').Y[row]
 active=npz(R/'observed/C1/G100_test_active.npz')
 eta=active.extra[row];st=int(active.loc[row])
 tabobs(z,y,z.s,inp/'首次.csv')
 tabobs(z,eta,[st],inp/'补测.csv')
 params=dict(input_hash=digest(ROOT/'input/G100.npz'),layout=z.spec,single=float(pick(rows(T/'Amin.csv'),compare='disjoint')['threshold']),
     initial=cal['initial']['cut'],active=cal['active']['cut'])
 dum(inp/'校准.json',params)
 before=execute(inp/'首次.csv',cal=params)
 out=execute(inp/'首次.csv',inp/'补测.csv',params)
 assert before['before']==out['before']
 dum(result/'首次.json',before);dum(result/'补测后.json',out)
 summary=[]
 for label,v0,ix in [('initial',out['before'],a.initial_size[row]),('active',out['after'],a.active_size[row])]:
  assert v0['size']==ix
  for j,r in enumerate(v0['retained']):
   summary.append(dict(stage=label,order=j+1,members1='+'.join(map(str,r['members1'])),d1=r['dhat'][0] if r['dhat']else'',d2=r['dhat'][1] if len(r['dhat'])==2 else'',
       score=r['score'],gap=r['gap'],cutoff=r['allowance']))
 tab(result/'保留方案.csv',summary)
 assert out['before']['request_station1']==z.nodes[st]+1
 assert np.max(abs(y-input_rows(z,inp/'首次.csv',z.s)))<1e-10
 meta=dict(case_row1=int(row+1),I1=t.I[row]+1,ends1=z.c[t.I[row]]+1,d=t.d[row],test_nodes1=z.nodes[h.points]+1,criterion_n=int(v.sum()))
 dum(truth/'真值.json',meta)
 u,n=solve_held(z,t.I[row],t.d[row],h)
 checks=[]
 for action,pairs in [('nominal',[]),('first_best',list(zip(out['before']['best']['members1'],out['before']['best']['dhat']))),('active',[(x['member1'],x['dhat'])for x in out['after']['common_update']]),('bounded',[(x['member1'],x['dhat'])for x in out['bounded_after']['proposal']])]:
  I=np.full(2,z.m);d=np.zeros(2)
  for j,(v1,d1)in enumerate(pairs):I[j]=v1-1;d[j]=d1
  du,dn=solve_held(z,I,d,h)
  errU=((u-du)**2).mean(0);errN=((n-dn)**2).mean(0)
  if action in ('nominal','active'):
   assert np.max(abs(errU-getattr(a,('initial_nominal'if action=='nominal'else'active_shared')+'_eu')[row]))<1e-7
  for j in range(3):
   checks.append(dict(action=action,cond=j+1,z_um=np.sqrt(errU[j]),force_N=np.sqrt(errN[j])))
 tab(truth/'换载.csv',checks)
 print('row',row+1,'truth',t.I[row]+1,t.d[row],'first',out['before']['size'],out['before']['request_station1'],'after',out['after']['size'])
 neg=(a.initial_typ==2)&a.active_shared_wrong
 if neg.any():
  k=int(np.flatnonzero(neg)[0]);ix=active.top[k,0];common=active.common[k];assert any(common)
  bad=dict(case_row1=k+1,truth1=t.I[k]+1,d=t.d[k],members1=z.catalog[ix][common]+1,dhat=active.d[k,0][common],
     extra1=z.nodes[active.loc[k]]+1,size=int(active.size[k]),nom_um=np.sqrt(a.active_nominal_eu[k]),corrected_um=np.sqrt(a.active_shared_eu[k]))
  dum(truth/'错写反例.json',bad)
  yb=npz(R/'observed/C1/G100_test_Y.npz').Y[k]
  tabobs(z,yb,z.s,truth/'反例首次.csv');tabobs(z,active.extra[k],[int(active.loc[k])],truth/'反例补测.csv')
  bo=execute(truth/'反例首次.csv',truth/'反例补测.csv',params)
  assert [r['member1']for r in bo['after']['common_update']]==bad['members1'].tolist()
  dum(truth/'反例反演.json',bo)
if __name__=='__main__':create()

