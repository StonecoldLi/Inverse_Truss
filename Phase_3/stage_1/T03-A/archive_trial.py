"""One-time snapshot of exactly the files in the first release and its index."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from auditlog import measured
from common import *
from zipfile import ZipFile,ZIP_STORED,ZIP_DEFLATED
STAMP='8d343d51da3ea8c983f63de94d5c8964213f4c37e8dbd5fb0bb1dc94512f0e5c'
ARCH='history/T03-A.1.zip'
def archive():
    need(hashfile('manifest.csv')==STAMP,'previous release only')
    names={r['file']:r['sha256'] for r in read('manifest.csv')}
    need(len(names)==516,'file count')
    names['manifest.csv']=STAMP
    for f,h in names.items():need(hashfile(f)==h,f)
    with ZipFile(ARCH,'x') as z:
        for f in names:z.write(f,f,compress_type=ZIP_STORED if f.endswith(('.pt','.npz','.png')) else ZIP_DEFLATED)
    with ZipFile(ARCH) as z:
        for f,h in names.items():need(sha(z.read(f))==h,f)
    dump('revision/prior.json',dict(archive=ARCH,sha256=hashfile(ARCH),files=names))
    return dict(files=len(names),manifest=STAMP,archive=hashfile(ARCH))
if __name__=='__main__':measured('archive',archive)
