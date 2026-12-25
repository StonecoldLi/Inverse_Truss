"""S3-02 1.1 evaluator. Fixed replay, no new stream, calibration, fitting or grading.
--record creates a separate replay receipt once. Default does not write.
"""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import sys,subprocess,io,time,json,csv,hashlib,platform
from pathlib import Path
from datetime import datetime
E=Path(__file__).resolve().parent
D=E.parent
W=D.parent
ROOT=W.parents[3]
P=ROOT/'Phase_3'
OLD=P/'stage_2/S2-06/work/continuous'
PRE=P/'stage_3/S3-01/work'
sys.path[:0]=[str(E),str(D),str(W)]
import numpy as np
import psutil,threadpoolctl
from pipeio import send,receive
from check_input import verify_all
import argparse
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
def record(p,raw):
    if CREATE:
        with p.open('xb') as f:
            f.write(raw)
    return sha(raw)
def rel(p):
    return p.relative_to(ROOT).as_posix()
def rng(branch,index,kind,frame=0):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        326120201,spawn_key=(branch,index,kind,0,frame))))

def check_pools(start,finish=None):
    def identities(p):
        pools=p.get('pools')
        check(pools and all(x['num_threads']==1 for x in pools),'pool count')
        return sorted((x['internal_api'],x['filepath'],x['version']) for x in pools)
    before=identities(start)
    if finish is not None:
        check(before==identities(finish),'pool identity')

def replay(access,progress):
    t0=time.perf_counter()
    def event(role,path,h,fields,key='-',reason='allow'):
        access.append(dict(at=now(),batch='02pilot1-replay-v1_1',role=role,path=path,sha256=h,fields=fields,key=key,decision=reason))
    def read(p,fields,role='issuer',key='-',pin=None):
        raw=p.read_bytes()
        h=sha(raw)
        event(role,rel(p),h,fields,key)
        if pin is not None: check(h==pin,'source version '+rel(p))
        return raw
    for f in (D/'plan.md',W/'pipeio.py',D/'infer.py',D/'scorer.py',D/'integrals.py',
              Path(__file__).resolve(),E/'check_input.py'):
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
        check_pools(start)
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
                                alarm='?',used_scalar=4*len(sel),missing='-',action='hold',version='1.1'))
                    check(set(mat)==set(rawmat) and all(u.shape==(m,) for u in mat.values()),'matrix')
                    for k in rawmat: rawmat[k].append(mat[k])
                    elapsed.append(dict(token=token,g=g,layout=layout,peak=out['peak'],**out['cost']))
                    progress.update(stage='predict',processed=len(elapsed),issues=issues)
                    pred.append(dict(token=token,layout=layout,M=m,offset=offset,stamp=out['stamp'],
                                     checks=checks,pred=out['pred']))
                    offset+=m
                if g==25 and issues:
                    raise ValueError('first-graph mismatch '+str(issues[:2]))
            if psutil.Process().memory_info().peak_wset>4*1024**3: raise MemoryError('issuer')
        final,_=dispatch('stop','-')
        check(not final['denied'] and proc.wait(timeout=20)==0,'worker guard')
        check_pools(start,final)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()
    check(len(pred)==620==len(set(t['token'] for t in pred)),'case roster')
    # Freeze raw predictions BEFORE making the key table available.
    packet=io.BytesIO()
    np.savez(packet,**{k:np.concatenate(v) for k,v in rawmat.items()})
    progress['stage']='freeze'
    # Commit digests of regenerated packets before reading any v1.0 predictions.
    blobs={'submission.jsonl':b''.join(map(encode,pred)), 'logweights.npz':packet.getvalue(),
           'failures.csv':csvbytes(issues,['token','method','stage','reason','alarm','used_scalar','missing','action','version'])}
    digests={k:sha(buf) for k,buf in blobs.items()}
    resources={name:record(E/name,csvbytes(rows)) for name,rows in
               [('runtime.csv',elapsed),('offline.csv',offline),('access.csv',access)]}
    note=dict(batch='02pilot1-replay-v1_1',start=start,finish=final,python=sys.version,
              numpy=np.__version__,cpu=platform.processor(),peak_issuer=psutil.Process().memory_info().peak_wset,
              seconds=time.perf_counter()-t0,at=now(),n=len(pred),rows=offset,issues=len(issues),
              prediction_sha256=digests,resources=resources)
    receipt=record(E/'receipt.json',encode(note))
    check(not issues and offset==1109600,'incomplete replay or reference mismatch')
    progress['stage']='compare'
    n0=len(access)
    old=W/'evaluation'
    archived=json.loads(read(old/'receipt.json','hashes','compare',
                       pin='111ed5fa1c2bf8c7daad0630ca1b8d21f98e5d7002d2ab6672245ea18d222f0e'))
    for name,h in digests.items():
        check(h==archived['hashes'][name],'different regenerated '+name)
        check(blobs[name]==read(old/name,'frozen packet','compare',pin=h),'bytes '+name)
    verify_all({row['token']:row for row in pred},io.BytesIO(blobs['logweights.npz']))
    keys=json.loads(read(old/'key_receipt.json','truth digest','compare',
                    pin='01b80b22106da03ecdc905bdd7aa3c9f064b327f4744a7600e21fe3bd1942d42'))
    check(sha(csvbytes(truth))==keys['truth'],'changed generator')
    result=dict(at=now(),receipt=receipt,prediction_bytes_equal=True,truth_sha256=keys['truth'],
                checked_vectors=len(pred)*3,access=access[n0:])
    record(E/'match.json',encode(result))
    print('PASS 620 frozen inputs, 1109600 positions, 1860 vectors, byte-identical prediction packets')
    print('single-thread pools',len(start['pools']),len(final['pools']),'denied',final['denied'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    CREATE=parser.parse_args().record
    if CREATE:
        for name in ('runtime.csv','offline.csv','access.csv','receipt.json','match.json'):
            check(not (E/name).exists(),'already recorded '+name)
    progress=dict(stage='setup',processed=0,issues=[])
    log=[]
    try:
        replay(log,progress)
    except BaseException as exc:
        report=dict(at=now(),**progress,error=repr(exc),access=log)
        if CREATE:
            record(E/('abort-'+str(time.time_ns())+'.json'),encode(report))
        else:
            print(encode(dict(at=report['at'],**progress,error=repr(exc))).decode(),file=sys.stderr)
        raise
