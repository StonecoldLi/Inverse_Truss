"""Archive-only. Freeze decisions before reading any labels or restoration arrays."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,io,csv,json,sys,datetime,time
from pathlib import Path
import numpy as np
import psutil,threadpoolctl

W=Path(__file__).resolve().parent
ROOT=W.parents[3]
P=ROOT/'Phase_3'
B=P/'stage_3'
H=P/'stage_2/S2-06/work'
C=H/'continuous'
R=H/'restoration'
V=B/'前期思考/ver_2'
N=60000
LAYOUTS=('z_55','xyz_35')
QS=('4','2','1','0.5','0.2','0.1','0.05','never')
PIN='de33b6b69595a09926f3736bf48b2aa03b39f648ef15e4b5af7bf9980cca7a6d'
ACCESS=[]

def need(t,msg):
    if not t: raise ValueError(msg)
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha(b):
    return hashlib.sha256(b).hexdigest()
def rel(p):
    return p.relative_to(ROOT).as_posix()
def read(p,fields,role='evaluation',pin=None):
    raw=p.read_bytes()
    h=sha(raw)
    ok=pin is None or pin==h
    ACCESS.append(dict(at=now(),role=role,path=rel(p),fields=fields,sha256=h,decision='allow' if ok else 'reject'))
    need(ok,'input digest '+rel(p))
    return raw
def table(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
def enc(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
def emit(rows):
    f=io.StringIO(newline='')
    wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
    return f.getvalue().encode('utf-8-sig')
def save(name,raw,make):
    target=W/name
    if make:
        with target.open('xb') as f: f.write(raw)
    need(sha(target.read_bytes())==sha(raw),'mismatch '+str(name))
    return sha(raw)
def pools():
    r=threadpoolctl.threadpool_info()
    need(r and all(v['num_threads']==1 for v in r),'thread count')
    return r
def peak():
    mem=psutil.Process().memory_info()
    return getattr(mem,'peak_wset',mem.rss)
def budget(start):
    need(peak()<4*2**30 and time.perf_counter()-start<900,'resource limit')

def main(build):
    start=time.perf_counter()
    ACCESS.clear()
    pools()
    np.eye(3) @ np.ones(3)  # Load the optional OpenMP runtime before snapshots.
    before=pools()
    pins={}
    for node in (W/'plan.md',W/'freeze.py',B/'S3-01/key/decision.md',B/'S3-02/key/decision.md'):
        pins[rel(node)]=sha(read(node,'version','archive_freeze'))
    need(read(C/'submission.sha256','recorded digest','archive_freeze').decode('ascii').strip()==PIN,'digest')
    raw=read(C/'submission.npz','designs,modes,score,ids,point / B_cont','archive_freeze',PIN)
    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
        need(tuple(f['designs'])==LAYOUTS,'layouts')
        j=list(f['modes']).index('B_cont')
        a,s,x=[f[k][:,:,j].copy() for k in ('ids','score','point')]
    need(s.shape==x.shape==(3*N,2) and a.shape==(3*N,2,3),'submission axes')
    need(np.isfinite(s).all() and np.isfinite(x).all() and (x>=0).all(),'finite')
    need((a>=-1).all() and not ((a[:,:,:-1]<0)&(a[:,:,1:]>=0)).any(),'padding')
    for i,k in [(0,1),(0,2),(1,2)]:
        need(not ((a[:,:,i]>=0)&(a[:,:,i]==a[:,:,k])).any(),'duplicate')
    c=np.sort(s[:N],axis=0)
    # Integer basis points, avoid floating rank rounding.
    ranks=np.array([(N*(10000-bp)+9999)//10000 for bp in (400,200,100,50,20,10,5)])
    tau=c[ranks-1,:].T
    test=s[N:]; pre=a[N:]; pt=x[N:]
    unique=(pt>0)
    need((pre[:,:,0][unique]>=0).all() and (pt[unique]>=.1-1e-15).all() and
         (pt[unique]<=.25+1e-15).all(),'archived point')
    alarm=test>tau[:,0]
    issued=np.where(alarm[:,:,None],pre,-1)
    writes=np.zeros((2*N,2,8),dtype=bool)
    writes[:,:,:7]=alarm[:,:,None]&unique[:,:,None]&(test[:,:,None]>tau)
    need(not (writes[:,:,1:]&~writes[:,:,:-1]).any(),'nesting')
    need((writes[:,:,0]==alarm).all(),'pilot assumed writable alarms; investigate separate branch')
    # Archive zero-based IDs and raw points, no new calls to inference.
    data=io.BytesIO()
    np.savez_compressed(data,row0=np.arange(N,3*N),score=test,ids=pre,issued=issued,
                       point=pt,alarm=alarm,eligible=unique,write=writes,tau=tau)
    lines=[]
    for i,l in enumerate(LAYOUTS):
        for k,q in enumerate(QS):
            t=tau[i,k] if k<7 else None
            lines.append(dict(design=l,q_pct=q,alarm_tau=tau[i,0],alarm_rank=57600,
                 update_tau=t,rank=int(ranks[k]) if k<7 else None,cal_n=N,
                 equal=int((s[:N,i]==t).sum()) if k<7 else None,
                 above=int((s[:N,i]>t).sum()) if k<7 else None,
                 test_equal=int((test[:,i]==t).sum()) if k<7 else None,
                 outside_endpoint=int((((pt[:,i]>.25)|(pt[:,i]<.10))&writes[:,i,k]).sum()),
                 list_sha256=sha(issued[:,i].tobytes()),alarm_sha256=sha(alarm[:,i].tobytes()),
                 write_sha256=sha(writes[:,i,k].tobytes())))
    need(before==pools(),'thread change')
    budget(start)
    files={n:save(n,b,build) for n,b in [('decisions.npz',data.getvalue()),('thresholds.csv',emit(lines))]}
    if build:
        files['freeze_access.csv']=save('freeze_access.csv',emit(ACCESS),True)
        save('freeze_receipt.json',enc(dict(at=now(),submission=PIN,versions=pins,files=files,
            modes=['B_cont'],keys_read=False,process='historical action reconstruction',elapsed=time.perf_counter()-start,
            peak_bytes=peak(),pools=before)),True)
    else:
        rec=json.loads((W/'freeze_receipt.json').read_bytes())
        need(pins==rec['versions'] and all(rec['files'][n]==h for n,h in files.items()),'receipt')
    print('PASS frozen lists, alarms and 8 policies, both layouts. No labels loaded.')
if __name__=='__main__':
    need(sys.argv[1:] in ([],['--build']),'arguments')
    main(bool(sys.argv[1:]))
