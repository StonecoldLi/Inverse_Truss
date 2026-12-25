"""Evaluator-side generator/issuer. Only --build creates an initial submission.
No label travels into the separate -I inference process. Default = read-only replay.
"""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import sys,subprocess,io,time,json,csv,hashlib,platform
from pathlib import Path
from datetime import datetime
E=Path(__file__).resolve().parent
D=E.parent
ROOT=D.parents[3]
P=ROOT/'Phase_3'
OLD=P/'stage_2/S2-06/work/continuous'
PRE=P/'stage_3/S3-01/work'
sys.path.insert(0,str(D))
import numpy as np
import psutil,threadpoolctl
from pipeio import send,receive
CREATE=sys.argv[1:]==['--build']
SIG=.00125
def check(ok,msg):
    if not ok: raise ValueError(msg)
def now():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha(data):
    return hashlib.sha256(data).hexdigest()
def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def csvbytes(rows,cols=None):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=cols or list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode('utf-8-sig')
def keep(path,data):
    if CREATE:
        with path.open('xb') as f: f.write(data)
    else:
        check(path.read_bytes()==data,'replay differs: '+path.name)
    return sha(data)
def rel(p):
    return p.relative_to(ROOT).as_posix()
def rng(branch,index,kind,frame=0):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        326120201,spawn_key=(branch,index,kind,0,frame))))

def main():
    t0=time.perf_counter()
    access=[]
    def event(role,path,h,fields,key='-',reason='allow'):
        access.append(dict(at=now(),batch='02pilot1',role=role,path=path,sha256=h,fields=fields,key=key,decision=reason))
    def read(p,fields,role='issuer',key='-',pin=None):
        raw=p.read_bytes()
        h=sha(raw)
        event(role,rel(p),h,fields,key)
        if pin is not None: check(h==pin,'source version '+rel(p))
        return raw
    if CREATE:
        for x in ('receipt.json','truth.csv','logweights.npz','submission.jsonl','failures.csv'):
            check(not (E/x).exists(),'do not overwrite '+x)
    for f in (D/'plan.md',D/'pipeio.py',D/'infer.py',D/'scorer.py',D/'integrals.py',Path(__file__).resolve()):
        read(f,'code or plan','version')
    stamp=json.loads(read(OLD/'simulation.json','inputs'))['inputs']
    read(OLD/'predictor.py','fit','version',pin=stamp[r'stage_2\S2-06\work\continuous\predictor.py'])
    seed=read(PRE/'evaluation/streams.csv','S3-02.pilot',pin='6284e7002297937921b22da660935e7839807b9556f3b7b67b9870970835ea9f')
    check(next(r for r in csv.DictReader(seed.decode('utf-8-sig').splitlines()) if r['task']=='S3-02')['pilot']=='326120201','pilot')
    roster=read(PRE/'split.csv','g,role,fold,design,members,free_z,family,p_Z55,p_XYZ35',pin='c83ae41f0d3c62fcb0a9b8f2ef4fcb7f77567e32147d2fc93984ad2ca5f706fb')
    data=list(csv.DictReader(roster.decode('utf-8-sig').splitlines()))
    check([int(r['g']) for r in data]==list(range(25,55)) and all(r['role']=='dev' for r in data),'roster')
    def load(path,keys,g):
        raw=read(P/path,','.join(keys),key=g,pin=stamp[str(Path(path)).replace('/','\\')])
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            return [z[k] for k in keys]
    def storefile(name,raw,fields):
        h=keep(E/name,raw)
        event('freeze',rel(E/name),h,fields)
        return h
    pred,truth,elapsed,rawmat,issues,offline=[],[],[],{k:[] for k in ['A','B','C','mean','second']},[],[]
    offset=0
    proc=subprocess.Popen([sys.executable,'-I','-B','-X','utf8',str(D/'infer.py')],
                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=D,bufsize=2**20)
    def dispatch(command,opaque,**x):
        stamp=send(proc.stdin,command,**x)
        event('send','stdin/'+command,stamp,','.join(x),opaque)
        out,mat,h=receive(proc.stdout)
        event('receive','stdout/'+command,h,','.join([*out,*mat]),opaque)
        if command!='stop': check(out.get('stamp')==stamp,'transport')
        check('error' not in out,str(out.get('error')))
        return out,mat
    try:
        start=receive(proc.stdout)[0]
        for graph in data:
            g=int(graph['g'])
            tic=time.perf_counter()
            free,role,rho,N=load(f'stage_1/T03-A/registry/{g}.npz',['free','member_role','rho','N'],g)
            bucket='pilot' if g in (35,44,53) else 'design'
            G,order,N2=load(f'stage_2/S2-03/work/artifacts/{bucket}/g{g}/operator.npz',['G','100_z','N'],g)
            n=len(order); m=len(role)
            check(m==int(graph['members']) and n==int(graph['free_z']) and len(rho)==m,'sizes')
            check(N.shape==(m,2) and np.max(abs(N-N2))<1e-7 and
                np.array_equal(np.sort(order),np.flatnonzero(free%3==2)), 'nominal keys')
            tri=free[order[:int(graph['p_XYZ35'])],None]-np.arange(2,-1,-1)
            xyz=np.searchsorted(free,tri)
            check(np.array_equal(free[xyz],tri),'station direction')
            layouts={'z_55':order[:int(graph['p_Z55'])],'xyz_35':xyz.ravel()}
            if g<=34: layouts['xyz_all']=np.arange(len(free))
            _,cls=np.unique(role,return_inverse=True)
            cls=cls.ravel()
            read_ms=1000*(time.perf_counter()-tic)
            cases=[]
            for branch,count in ((11,3),(12,3),(13,2 if g<=34 else 1)):
                for j in range(count):
                    index=(g-25)*3+j
                    pair=sha(('02p1/'+str(branch)+'/'+str(index)).encode())[:20]
                    eps=SIG*(rng(branch,index,6,1).standard_normal((len(free),2))-
                             rng(branch,index,5,0).standard_normal((len(free),2)))
                    rod=-1
                    if branch==13:
                        group=int(rng(branch,index,2).integers(0,3))
                        rod=int(rng(branch,index,3).choice(np.flatnonzero(cls==group)))
                        u=rng(branch,index,4).uniform()
                        versions=[('cont',.10+.15*u),('disc',.10 if u<.5 else .25)]
                    else:
                        versions=[('cal' if branch==11 else 'health',0.)]
                    for kind,loss in versions:
                        val=eps if not loss else eps+G[rod,:,None]*N2[rod,None,:]*(loss/(1.-rho[rod]*loss))
                        cases.append((pair,kind,branch,index,rod,loss,val))
            for layout,sel in layouts.items():
                tic=time.perf_counter()
                T=G[:,sel,None]*N2[:,None,:]
                build_ms=1000*(time.perf_counter()-tic)
                info,_=dispatch('model',f'{g}/{layout}',T=T,rho=rho,role=cls)
                offline.append(dict(g=g,layout=layout,shared_load_ms=read_ms,build_ms=build_ms,**info))
                for pair,kind,branch,index,rod,loss,val in cases:
                    token=sha((pair+kind+layout).encode())[:24]
                    out,mat=dispatch('case',token,delta=val[sel])
                    truth.append(dict(token=token,pair=pair,g=g,family=graph['family'],fold=graph['fold'],
                        exposed=graph['design'],layout=layout,kind=kind,branch=branch,index=index,M=m,
                        member=rod+1,d=loss,role=str(role[rod]) if rod>=0 else '-'))
                    checks=out['checks']
                    for method in 'ABC':
                        v=checks[method]
                        valid=(v['max_ratio']<=1 and v['same']) if method=='C' else v['match']
                        if not valid:
                            issues.append(dict(token=token,method=method,stage='pre',reason='reference_mismatch',
                                alarm='?',used_scalar=4*len(sel),missing='-',action='hold',version='1.0'))
                    check(set(mat)==set(rawmat) and all(u.shape==(m,) for u in mat.values()),'matrix')
                    for k in rawmat: rawmat[k].append(mat[k])
                    elapsed.append(dict(token=token,g=g,layout=layout,peak=out['peak'],**out['ns']))
                    pred.append(dict(token=token,layout=layout,M=m,offset=offset,stamp=out['stamp'],
                                     checks=checks,pred=out['pred']))
                    offset+=m
                if g==25 and issues:
                    raise ValueError('first-graph mismatch '+str(issues[:2]))
            if psutil.Process().memory_info().peak_wset>4*1024**3: raise MemoryError('issuer')
        final,_=dispatch('stop','-')
        check(not final['denied'] and proc.wait(timeout=20)==0,'worker guard')
    except BaseException as e:
        proc.kill()
        if CREATE:
            with (E/'abort.json').open('xb') as f: f.write(encode(dict(error=repr(e),partial=len(pred),issues=issues,access=access)))
        raise
    check(len(pred)==620==len(set(t['token'] for t in pred)),'case roster')
    # Freeze raw predictions BEFORE making the key table available.
    packet=io.BytesIO()
    np.savez(packet,**{k:np.concatenate(v) for k,v in rawmat.items()})
    receipts={}
    for name,buf,what in [('submission.jsonl',b''.join(encode(r) for r in pred),'token,M,scores,pre,leader,point,checks'),
            ('logweights.npz',packet.getvalue(),'A,B,C,mean,second; ragged by offset,M'),
            ('failures.csv',csvbytes(issues,['token','method','stage','reason','alarm','used_scalar','missing','action','version']),'all')]:
        receipts[name]=storefile(name,buf,what)
    if CREATE:
        for name,rows in [('runtime.csv',elapsed),('offline.csv',offline)]:
            receipts[name]=storefile(name,csvbytes(rows),'raw resources')
        receipts['access.csv']=keep(E/'access.csv',csvbytes(access))
        note=dict(start=start,finish=final,python=sys.version,numpy=np.__version__,cpu=platform.processor(),
                  peak_issuer=psutil.Process().memory_info().peak_wset,seconds=time.perf_counter()-t0,
                  at=now(),n=len(pred),rows=offset,issues=len(issues),hashes=receipts)
        keep(E/'receipt.json',encode(note))
    else:
        old=json.loads((E/'receipt.json').read_bytes())['hashes']
        check(all(old[k]==v for k,v in receipts.items()),'receipt mismatch')
    h=keep(E/'truth.csv',csvbytes(truth))
    if CREATE:
        keep(E/'key_receipt.json',encode(dict(at=now(),truth=h,receipt=sha((E/'receipt.json').read_bytes()))))
    print('pilot',len(pred),'layout cases,',offset,'candidate rows, issues',len(issues), 'seconds',time.perf_counter()-t0)

if __name__=='__main__': main()
