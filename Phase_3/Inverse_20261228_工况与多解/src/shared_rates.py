"""Issue shared-rod proposals with simultaneous magnitude restrictions; evaluate separately."""
from severity import observations,measure
from enclose import *
from ccases import cases,counts,basis,frozen,ref_fits
def reconstruct(z,y,o,cut):
 # Only supports containing a known common member can be present.
 ref=z.catalog[o.top[:,0]];common=o.common.astype(bool)
 head=ref[np.arange(len(y)),common.argmax(1)]
 sel=common.any(1);active=np.flatnonzero(sel)
 assert np.all(head[sel]<z.m)
 allhits=[];answers=[]
 for start in range(0,len(active),96):
  a=active[start:start+96];i=head[a,None];j=np.arange(z.m)[None,:]
  ids=np.stack([np.minimum(i,j),np.where(i==j,z.m,np.maximum(i,j))],axis=2).reshape(-1,2)
  q=np.repeat(a,z.m)
  score=ref_fits(z,y[q],ids,o.loc[q],o.extra[q])
  diff=o.vals[q,0]-score
  assert diff.min()>-1.e-5,diff.min()
  keep=diff<=np.where(ids[:,1]==z.m,cut[1],cut[2])+1.e-8
  allhits.append(q[keep]);answers.append(ids[keep])
 row=np.concatenate(allhits);I=np.vstack(answers)
 assert np.array_equal(np.bincount(row,minlength=len(y)),o.size*sel)
 for b in range(2):
  present=(ref[row,b,None]==I).any(1)&(ref[row,b]<z.m)
  included=(np.bincount(row,weights=present,minlength=len(y))==o.size)
  assert np.array_equal(included,common[:,b])
 return row,I
def reconstruct_file(g,trial=None):
 z=basis(frozen(g,'lean'));y,o=observations(g) if trial is None else trial[:2]
 cuts=J(R/f'observed/C1/G{g}_cuts.json')['active']['cut']
 folder=R/'observed/C1d' if trial is None else trial[2];folder.mkdir(parents=True,exist_ok=True)
 f=folder/f'G{g}_retained.npz';ts=time.perf_counter()
 if not f.exists():
  q,I=reconstruct(z,y,o,cuts);store(f,row=q,I=I)
 else:i=npz(f);q=i.row;I=i.I
 print('incidence',g,len(q),round(time.perf_counter()-ts,1),flush=True)
 save=folder/f'G{g}_actions.npz'
 if save.exists():return
 top=z.catalog[o.top[:,0]];lo=np.full(top.shape,1.);hi=np.zeros(top.shape)
 check=0;outside=0
 for typ in (1,2):
  ix=np.flatnonzero((I<z.m).sum(1)==typ)
  print('type',typ,len(ix),flush=True)
  for pos in range(0,len(ix),256):
   sub=ix[pos:pos+256];r=q[sub];sel=I[sub,:typ]
   c=reduce(z,sel,y[r],o.loc[r],o.extra[r])
   l,u,ok=hull(c)
   if pos%16384==0:
    a,b,v=outer(c)
    assert np.all(~v|ok)and np.all((l[v]<=a[v]+1.e-9)&(u[v]>=b[v]-1.e-9)),(g,typ,pos)
    check+=len(v);outside+=int((ok!=v).sum())
    if pos%65536==0:print('passed',typ,pos,round(time.perf_counter()-ts,2),flush=True)
   for j in range(2):
    for k in range(typ):
     keep=ok&o.common[r,j]&(top[r,j]==sel[:,k])
     np.minimum.at(lo[:,j],r[keep],l[keep,k]);np.maximum.at(hi[:,j],r[keep],u[keep,k])
 d=o.d[:,0]
 tight,use,t=intersect(lo,hi,o.common,d)
 assert not np.any(tight&~use) and np.allclose(t[tight],d[tight])
 assert not np.any(use&~o.common)
 store(save,I=top,d=d,lo=lo,hi=hi,original=o.common,unaltered=tight,within=use,adjusted=t,checks=check,difference=outside)
 print('issued',g,round(time.perf_counter()-ts,1),'nonempty',use.sum(),flush=True)
def issue():
 for g in [100,35]:reconstruct_file(g)
 f=K/'C1d_动作摘要.json';record=dict(plan=digest(L/'C1d.md'),actions=integrity(R/'observed/C1d'),mesh=MESH)
 if f.exists():assert J(f)==record
 else:dum(f,record)
def grade():
 folder=R/'observed/C1d';ref=J(K/'C1d_动作摘要.json')
 assert ref['plan']==digest(L/'C1d.md');checkdir(folder,ref['actions']);risk=[];verify=[]
 for g in [100,35]:
  a=npz(folder/f'G{g}_actions.npz');z=basis(frozen(g,'lean'));t=cases(z,counts(),'test')
  r=npz(folder/f'G{g}_retained.npz')
  verify.append(dict(g=g,unique_rows=len(np.unique(r.row)),row_pairs=len(r.row),checks=int(a.checks),different_existence=int(a.difference)))
  for policy in ['original','unaltered','within']:
   if policy=='within':a.d=a.adjusted
   data=measure(z,a,t,policy)
   for item in data:
    h,n=item['bad'],item['den']
    lo,hi=cp(h,n,.05/48)if n else(0.,1.)
    item.update(lo=lo,hi=hi,pass5=int(n>0 and hi<=.05))
   risk+=data
   print(g,policy,[(x['writes'],x['bad'],x['complete'])for x in data])
 tab(T/'C1d.csv',risk);tab(K/'C1d_共有杆重建.csv',verify)
if __name__=='__main__':
 for w in sys.argv[1:]or['issue','grade']:
  {'issue':issue,'grade':grade}[w]()
