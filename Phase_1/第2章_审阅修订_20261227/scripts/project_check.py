"""Run ONLY in the original research tree. Strictly check the earlier 35 tables,
912 recorded sources and 103 deliverables, then check the additional sources.
A newly arrived review affects documentation, not the old solver inputs."""
import os,sys,csv,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
if not __debug__: raise RuntimeError('Omit -O')
D=Path(__file__).resolve().parents[1]
OLD=D.parent/'第2章_力学基准与核验收口_20261227'
sys.path.insert(0,str(OLD/'scripts'))
import verify_chapter2 as src
import document_checks
assert src.HERE==OLD
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def checklinks(folder,file):
    rr=read(file)
    for item in rr:
        f=folder/item['path']
        assert f.resolve().is_relative_to(folder) and f.is_file(),f
        assert f.stat().st_size==int(item['bytes']) and src.sha(f)==item['sha256'],f
    assert len({k['path'] for k in rr})==len(rr)
    return len(rr)
def main():
    sys.addaudithook(src.guard)
    files=src.compute()
    document_checks.check(files)
    assert len(files)==35
    for k,v in files.items():assert (OLD/k).read_bytes()==v.encode('utf-8'),k
    needed={p.relative_to(src.ROOT).as_posix() for p in src.SOURCES}
    sources=OLD/'reproduction/source_manifest.csv'
    saved={item['path'] for item in read(sources)}
    unlisted=needed-saved
    assert not unlisted,('Unlisted input read during original computation',sorted(unlisted)[:8])
    n=checklinks(src.ROOT,sources); m=checklinks(OLD,OLD/'manifest.csv')
    assert n==912 and m==103
    live={f.relative_to(OLD).as_posix() for f in OLD.rglob('*') if f.is_file() and f!=OLD/'manifest.csv'
          and f.relative_to(OLD).parts[0]!='_work' and not f.name.startswith('~$') and '__pycache__' not in f.parts}
    assert live=={r['path'] for r in read(OLD/'manifest.csv')}
    extras={k['path'] for k in src.make_sources()}-saved
    print('New names encountered by the earlier directory scan (not used in the old computation):',sorted(extras)[:4])
    print('Verified 35 old numerical tables and',n,'source hashes,',m,'baseline hashes.')
    items=read(D/'复核/输入快照来源.csv')
    for a in items:
        p=src.ROOT/a['source'];q=D/a['copy']
        assert p.resolve().is_relative_to(src.ROOT) and q.resolve().is_relative_to(D)
        assert src.sha(p)==a['sha256']==src.sha(q)
    print('Verified',len(items),'snapshot / original pairs.')
    if (D/'复核/审阅与原稿来源.csv').is_file():
        k=checklinks(src.ROOT,D/'复核/审阅与原稿来源.csv')
        print('Verified',k,'editorial and baseline-control inputs.')
if __name__=='__main__':main()
