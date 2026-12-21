"""Check a release, or build an archive outside the release directory."""
from run import *
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
def inventory():
    files=[]
    for p in D.rglob('*'):
        need(not p.is_symlink() and not (getattr(p.stat(),'st_file_attributes',0)&1024),'link')
        if p.is_dir():continue
        name=p.relative_to(D).as_posix()
        need('__pycache__' not in p.parts and not name.endswith('.pyc') and not name.startswith('/'),'unexpected entry')
        if name!='manifest.csv':files.append(name)
    return sorted(files)
def verify():
    items=read('manifest.csv')
    need([e['relative'] for e in items]==inventory(),'inventory')
    for e in items:
        p=D/e['relative']
        need(p.stat().st_size==int(e['bytes']) and hashfile(p)==e['sha256'],e['relative'])
    return [e['relative'] for e in items]+['manifest.csv']
def pack(out,items,create):
    need(not out.resolve().is_relative_to(D),'outside delivery')
    if create:
        with ZipFile(out,'x',compression=ZIP_DEFLATED,compresslevel=3) as z:
            for name in items:
                z.write(D/name,'T02-B/'+name,compress_type=ZIP_STORED if name.endswith(('.npz','.zip','.png','.pdf')) else ZIP_DEFLATED)
    with ZipFile(out) as z:
        need(z.namelist()==['T02-B/'+k for k in items],'zip names')
        for name in items:
            with z.open('T02-B/'+name) as f:
                h=hashlib.sha256()
                for b in iter(lambda:f.read(1048576),b''):h.update(b)
            need(h.hexdigest()==hashfile(name),name)
    print(out,out.stat().st_size)
if __name__=='__main__':
    if sys.argv[1:]==['--pin']:
        need(not (D/'proxy_pin.json').exists(),'pins already exist')
        dump('proxy_pin.json',{p+'/'+g+'.npz':hashfile(p+'/'+g+'.npz') for p in ('proxy0a','proxy11') for g in ('C2','F1')})
    else:
        if sys.argv[1:]==['--index']:
            need(not (D/'manifest.csv').exists(),'prior index')
            table('manifest.csv',[dict(relative=k,bytes=(D/k).stat().st_size,sha256=hashfile(k)) for k in inventory()])
        files=verify()
        if len(sys.argv)==3:
            need(sys.argv[1] in ('--pack','--check-zip'),'option')
            pack(Path(sys.argv[2]),files,sys.argv[1]=='--pack')
        print('Verified',len(files)-1,'files plus manifest')
