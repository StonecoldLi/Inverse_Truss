"""Archive the first execution before the action-tie correction. No historical input."""
from run import *
from zipfile import ZipFile,ZIP_DEFLATED
def main():
    folders=['submitted','requests','analysis','validation']
    orig=[p for d in folders for p in (D/d).iterdir() if p.is_file()]
    orig+=[p for p in (D/'visible').iterdir() if p.name=='supplement.json' or p.stem.endswith(('_pick','_random','_repeat'))]
    orig+=list(D.glob('*.csv'))+[D/p for p in ['identify.py','match.py','plan.md','config.json']]
    archive=path('history/first.zip')
    assert obj('validation/replay.json')['failed']==19
    with ZipFile(archive,'x',ZIP_DEFLATED,compresslevel=2) as z:
        for p in orig:z.write(p,p.relative_to(D).as_posix())
    with ZipFile(archive) as z:
        for p in orig:need(sha(z.read(p.relative_to(D).as_posix()))==hashfile(p),p)
    dump('history/receipt.json',dict(time=now(),count=len(orig),zip_sha=hashfile(archive),files={p.relative_to(D).as_posix():hashfile(p) for p in orig}))
    print(len(orig),hashfile(archive))
if __name__=='__main__':main()
