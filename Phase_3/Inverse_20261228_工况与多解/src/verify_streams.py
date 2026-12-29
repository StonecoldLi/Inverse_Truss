"""Check all locked protocols and (in the production folder) their sealed action streams, offline.
With --index-only compare config and stream registers. Does not claim an audit of raw streams in that mode.
"""
from pathlib import Path
from collections import defaultdict
import argparse,csv,hashlib,json,re
D=Path(__file__).resolve().parents[1]
def digest(path):
 h=hashlib.sha256()
 with path.open('rb')as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def key(s):
 return 'C1'if s.startswith('C1_G')else ('B14'if s.startswith('B14_')else s)
def check(index_only=False,from_root=D):
 base=from_root.resolve();folder=base/'run/observed';registry=base/'核查';plans=D/'plans'
 files=sorted(t for t in registry.glob('*_动作摘要.json') if all(k not in t.name.lower()for k in ['test','pilot']))
 if not files:raise ValueError('No registered experiments under '+str(registry))
 result=[];groups=defaultdict(set);done=0
 for f in files:
  name=f.name.split('_动作')[0]
  plan=key(name)+('.md'if name in ['C1c','C1d']else'.json')
  actual=digest(plans/plan);info=json.loads(f.read_text(encoding='utf-8-sig'))
  assert actual==next(info[k] for k in ('plan','config','inputs') if k in info),f
  store=folder/('C1'if name.startswith('C1_G')else name)
  a=info['actions'];combined=hashlib.sha256()
  assert len(a)>0
  count=0;side=0;side_bytes=0
  for tag,h in sorted(a.items()):
   full=(store/tag).resolve()
   assert store in full.parents and re.fullmatch('[0-9a-f]{64}',h)and tag not in groups[store],(name,tag)
   groups[store].add(tag)
   combined.update((tag+'\t'+h+'\n').encode('utf8'))
   if not index_only:
    assert full.is_file() and digest(full)==h,full
    count+=full.stat().st_size;done+=1
    if name in ('Amin','Axis','Across','Budget','Compare','Other','Extend'):
     # formal.py also saves <stem>.sha with the exact raw file and plan digests, in this order.
     meta=full.with_suffix('.sha')
     assert meta.is_file()and meta.read_text(encoding='ascii').split()==[h,actual],meta
     related=meta.relative_to(store).as_posix()
     assert related not in groups[store]and related not in a
     groups[store].add(related);side+=1;side_bytes+=meta.stat().st_size
  result.append(dict(series=name,reference=plan,plan_digest=actual,registry_digest=digest(f),n_entries=len(a),verified_sidecars=side if not index_only else '',sidecar_bytes=side_bytes if not index_only else '',
      list_digest=combined.hexdigest(),checked_bytes=count if not index_only else '',raw_checked=int(not index_only)))
 if not index_only:
  for store,found in groups.items():
   disk={p.relative_to(store).as_posix()for p in store.rglob('*') if p.is_file()}
   assert disk==found,(store,list(disk^found)[:3])
 print('config registers',len(result),'entries',sum(i['n_entries']for i in result),'raw files verified',done,'sidecars',sum(i['verified_sidecars'] or 0 for i in result),'bytes',sum(i['checked_bytes'] or 0 for i in result))
 return result
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--index-only',action='store_true')
 a.add_argument('--replay',type=Path,default=D);a.add_argument('--out',type=Path)
 x=a.parse_args();o=check(x.index_only,x.replay)
 if x.out:
  with x.out.open('x',encoding='utf-8-sig',newline='')as fp:
   w=csv.DictWriter(fp,list(o[0]));w.writeheader();w.writerows(o)
