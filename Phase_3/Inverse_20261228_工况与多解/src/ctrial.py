"""Class-wise split calibration; selection, re-acquisition and independent scoring of all support sets."""
from ccases import *
from multiscore import run,grouped,select_station,dev,torch
def pred(z,y,read_extra,strategy,initial=None,cut=None):
 if strategy=='initial':
  out=run(z,y,z.s,cut)
  extra={}
 else:
  if strategy=='fixed':loc=np.full(len(y),z.fixed_add)
  elif strategy=='repeat':loc=np.full(len(y),z.repeat)
  elif strategy=='active':loc=select_station(z,initial)
  else:raise ValueError(strategy)
  obs=read_extra(loc)
  out=grouped(z,y,obs,loc,cut)
  extra=dict(loc=loc,extra=obs)
 return out,extra
def prepare(tag,quick):
 p=counts(quick);folder=R/'observed'/tag;folder.mkdir(exist_ok=True,parents=True)
 file=folder/'plan.json' if quick else L/'C1.json'
 if file.exists():assert J(file)==p
 else:dum(file,p)
 return folder,p,file
def execute(g,tag,quick):
 folder,p,plan=prepare(tag,quick)
 start=time.perf_counter();z=basis(frozen(g,'lean'))
 ref=heldout(z)
 print(tag,g,len(z.catalog),'support sets',z.m0.nodes[ref.points]+1,'test points',flush=True)
 for part in ('cal','test'):
  # The measurement callback releases only a requested station, without class or severity.
  t=cases(z,p,part)
  Y=observe(z,t,p,part)
  raw=folder/f'G{g}_{part}_Y.npz'
  if raw.exists():assert np.array_equal(npz(raw).Y,Y)
  else:store(raw,Y=Y)
  if part=='test':
   cal=J(folder/f'G{g}_cuts.json')
   for s in strategies:assert cal[s]['sha']==digest(folder/f'G{g}_cal_{s}.npz')
  initial=None;cuts={}
  for s in strategies:
   file=folder/f'G{g}_{part}_{s}.npz'
   if not file.exists():
    cut=None if part=='cal' else cal[s]['cut']
    out,extra=pred(z,Y,lambda loc: observe(z,t,p,part,loc),s,initial,cut)
    store(file,**out,**extra)
    del out,extra
   o=vars(npz(file))
   if s=='initial':initial={k:o[k]for k in ('top','vals','d')}
   if part=='cal':
    refval=ref_fits(z,Y,t.I,o.get('loc'),o.get('extra'))
    gap=o['vals'][:,0]-refval
    assert gap.min()>-1.e-5
    cut=[]
    for k,coverage in enumerate(p['coverage']):
     gk=gap[t.typ==k];index=int(np.ceil((len(gk)+1)*coverage))
     assert index<=len(gk)
     cut.append(max(0.,float(np.sort(gk)[index-1])))
    cuts[s]=dict(cut=cut,sha=digest(file))
   else:assert np.all(o['size']>=1)
   print(g,part,s,len(Y),cuts[s]['cut']if part=='cal'else'locked',round(time.perf_counter()-start,2),flush=True)
   del o;torch.cuda.empty_cache()
  if part=='cal':
   fp=folder/f'G{g}_cuts.json'
   if fp.exists():assert J(fp)==cuts
   else:dum(fp,cuts)
  del t,Y,initial
 hs={p.name:digest(p)for p in sorted(folder.glob(f'G{g}_*'))}
 dum(K/(f'{tag}_G{g}_动作摘要.json'),dict(plan=digest(plan),actions=hs))
def main(glist=(100,35),quick=False):
 tag='Cpilot2' if quick else'C1'
 print('device',dev)
 for g in glist:execute(g,tag,quick)
if __name__=='__main__':main([int(a)for a in sys.argv[1:]if a.isdigit()]or[100,35],'test'in sys.argv[1:])

