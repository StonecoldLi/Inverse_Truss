"""S3-02 v1.2 verification. Only archived packets, no observations or random streams."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys

D=Path(__file__).resolve().parent
W=D.parent
ROOT=W.parents[3]
SEAL=D/'delivery.sha256'


def need(x,label):
    if not x:
        raise ValueError(label)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_sources():
    with (D/'sources.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    paths=set()
    for r in rows:
        p=(ROOT/r['path']).resolve()
        need(p.is_relative_to(ROOT/'Phase_3/stage_3') and p not in paths,p)
        if p.name=='astra_phase3_stage3_todo_v1.0_20261225.md' and sha(p)!=r['sha256']:
            print('NOTE recheck updated live checklist before any reuse',sha(p))
        else:
            need(sha(p)==r['sha256'],p)
        paths.add(p)
    need(len(paths)==11,'sources')
    for directory,n in ((W,63),(W/'v1_1',24)):
        manifest=directory/'delivery.sha256'
        need(manifest in paths,'unversioned source')
        entries=manifest.read_text(encoding='utf8').splitlines()
        need(len(entries)==n,manifest)
        for entry in entries:
            h,name=entry.split('  ',1)
            p=(directory/name).resolve()
            need(p.is_relative_to(directory) and p not in paths and sha(p)==h,p)
            paths.add(p)
    return paths


def packet():
    paths=verify_sources()
    files=sorted([p for p in D.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                  and p!=SEAL],key=lambda p:p.as_posix())
    for p in files:
        if p.suffix=='.md':
            for link in re.findall(r'\]\(([^)\n]+)\)',p.read_text(encoding='utf-8-sig')):
                q=(p.parent/link.split('#')[0]).resolve()
                need(q in paths or q in files or q==SEAL,link)
    return ''.join(sha(p)+'  '+p.relative_to(D).as_posix()+'\n' for p in files).encode()


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--seal',action='store_true',help='create local 1.2 manifest only once')
    create=a.parse_args().seal
    before=packet()
    if create:
        need(not SEAL.exists(),'already sealed')
    else:
        need(SEAL.read_bytes()==before,'1.2 manifest')
    for name in ('fixtures.py','archive.py','rounding.py'):
        subprocess.run([sys.executable,'-X','utf8','-B',str(D/name)],check=True)
    need(before==packet(),'input or report drift')
    if create:
        with SEAL.open('xb') as f:
            f.write(before)
    need(SEAL.read_bytes()==before,'1.2 seal')
    print('PASS original packages 63+24, 11 inputs,',len(before.splitlines()),'supplement files')


if __name__=='__main__':
    main()
