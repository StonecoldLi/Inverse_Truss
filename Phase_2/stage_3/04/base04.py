"""Isolated, immutable 04 outputs. No old writers called."""
from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parent
S=R.parent
sys.path.insert(0,str(S/'02'))
import setup02 as old
from setup02 import sha,read,js,hasharr,norm,rel,check,index,np,Counter,defaultdict
import json,hashlib,csv,io,gzip
def target(p):
    p=(R/p).resolve()
    assert p.is_relative_to(R)
    return p
def write(p,a):old.write(target(p),a)
def table(p,rs):old.table(target(p),rs)
def dump(p,a):old.dump(target(p),a)
def pack(p,**a):old.store(target(p),**a)
def load(p):return old.unpack(target(p))
def work(t):return R/'work'/t
families=('F1','C1','C2')
samples=[f'train_{f}_S{i}_01' for i in (4,5) for f in families]
keys=list(old.tr)
assert keys==[a['key'] for a in read(S/'02/load_plan.csv') if a['part']=='train']
healthy=read(S/'03/healthy_slots.csv')
tags=[r['tag'] for r in healthy[::50]]
assert len(healthy)==6500 and len(set(tags))==130 and set(tags)==set(old.train)
for i,t in enumerate(tags):
    for j,k in enumerate(keys):
        a=healthy[50*i+j]
        assert (a['tag'],a['state'],a['slot'],a['key'],a['parent'],a['view'])==(t,'H',str(j),k,old.records[t]['parent'],'train')
shared=[t for t in tags if old.records[t]['SM_order']]
assert sorted(int(old.records[t]['SM_order']) for t in shared)==list(range(1,79))
for flag,n in [('X_parent',9),('old_C',7),('pilot25',12)]:
    assert sum(int(old.records[t][flag]) for t in shared)==n
quota=[[8,9,9],[9,8,9],[9,9,8],[8,9,9],[9,8,9]]
def validate_counts(ts,rec,qs):
    assert Counter((rec[t]['scale'],rec[t]['family']) for t in ts)==Counter({('S'+str(i),f):n for i,row in enumerate(qs,1) for f,n in zip(families,row)})
validate_counts(shared,old.records,quota[:3])
assert Counter(old.records[t]['scale'] for t in tags)==dict(S1=44,S2=43,S3=43)

