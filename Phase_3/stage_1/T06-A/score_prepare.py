"""T06-A development-only packet sender and write-once receiver. Run with D:/anaconda/python.exe -I -B."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import sys,hashlib,json,csv,io,time,subprocess,datetime,random,psutil,threadpoolctl,numpy as np
R=Path(__file__).resolve().parent;A=R.parent;T=A/'T04-A';B=A/'T04-B';N=A/'T03-A'
now=lambda:datetime.datetime.now().astimezone().isoformat()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def one(f,x):
    with f.open('x',encoding='utf-8') as o:json.dump(x,o,ensure_ascii=False,indent=2)
def tab(f,ls):
    with f.open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=ls[0]);w.writeheader();w.writerows(ls)
def get(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def require(ok):
    if not ok:raise ValueError('missing, early, repeated, corrupted or incomplete development output')
def ready(run):
    require((run/'receipt.json').is_file() and (run/'answers.csv').is_file() and (run/'aux.json').is_file())
    v=get(run/'receipt.json')
    require(v['exit']==0 and v['n']==7200 and v['main']==sha(run/'answers.csv') and v['aux']==sha(run/'aux.json'))
    extra=get(run/'aux.json');require(extra['finished']['done']==7200 and extra['finished']['models']==30)
    require(v['freeze']==sha(B/'freeze.json') and v['checks']==sha(run/'binding.json'))
    for f,h in get(run/'binding.json')['inputs'].items():require(sha(A/f)==h)
    return v
def launch():
    assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
    start=time.perf_counter();small='--pilot' in sys.argv
    key=('pilot_' if small else 'dev_')+str(time.time_ns());dest=R/key;dest.mkdir()
    print('folder',key,flush=True)
    np.eye(2)@np.eye(2);pre=threadpoolctl.threadpool_info();assert all(t['num_threads']==1 for t in pre)
    G=range(25,26 if small else 55)
    secret=dest/'withheld_sentinel.txt';secret.write_text('synthetic test only; H4 is separately validated. No historical third response.',encoding='utf-8')
    F=get(B/'freeze.json');fold={int(t['g']):int(t['fold']) for t in rows(B/'split.csv')}
    assert set(fold)==set(range(25,55))
    for name in ['model.py','raw/physics.py','split.csv','fold0.json','fold1.json','fold2.json']:
        if name in F['sha256']:assert sha(B/name)==F['sha256'][name]
    sources=[B/n for n in ['split.csv','freeze.json','model.py','raw/physics.py','raw/physics_compat.py','fold0.json','fold1.json','fold2.json']]
    sources+=[T/'core.py',T/'inference.py',A/'T04-B_Review_KR/checklist_v1.12_after.txt',next(A.glob('*todo*.md'))]
    sources+=[R/k for k in ['infer_run.py','score_prepare.py','plan.md']]
    if (R/'score_grade.py').is_file():sources.append(R/'score_grade.py')
    sources+=[n/('%d.npz'%g) for g in G for n in (N/'registry',N/'replay',T/'cache')]
    inputs={p.relative_to(A).as_posix():sha(p) for p in sources}
    one(dest/'binding.json',dict(at=now(),inputs=inputs,graphs=list(G),frozen=sha(B/'freeze.json'),use='original folds only'))
    challenges={'questions':N/'replay/25.npz','truth':T/'truth.csv','generation':B/'raw/run.py','previous':B/'raw/features.csv','scores':B/'cases.csv','withheld_simulated':secret}
    assert all(q.is_file() for q in challenges.values())
    challenges={k:str(v) for k,v in challenges.items()}
    def pipe(item,body=b''):
        worker.stdin.write(json.dumps(item,separators=(',',':'),allow_nan=False).encode()+b'\n')
        if body:worker.stdin.write(body)
        worker.stdin.flush()
        line=worker.stdout.readline()
        if not line:raise RuntimeError('no worker answer; see worker.log')
        return json.loads(line)
    lst=[];control=[];limit=0;startwall=now()
    with (dest/'worker.log').open('xb') as log:
        worker=subprocess.Popen([sys.executable,'-I','-B','-u',str(R/'infer_run.py')],cwd=dest,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            ps=psutil.Process(worker.pid)
            ready0=pipe(challenges);assert len(ready0['access'])==6
            for g in G:
                with np.load(N/'registry'/('%d.npz'%g),allow_pickle=False) as x,np.load(N/'replay'/('%d.npz'%g),allow_pickle=False) as o,np.load(T/'cache'/('%d.npz'%g),allow_pickle=False) as c:
                    p=len(x['pick']);loc=x['xyz_m'][x['pick']];rr=c['row']
                    assert len(rr)==len(set(rr))==40 and np.array_equal(c['delta'][:,:p],o['delta_mm'][rr])
                    s=io.BytesIO();np.savez(s,T=x['T'],rho=x['rho'],ids=x['member_ids'],sigma=x['sigma'],loc=loc)
                    model=F['models'][fold[g]];assert model['fold']==fold[g]
                    pars={k:{q:model[k][q] for q in ['a','b']} for k in ('p','q')}
                    body=s.getvalue()
                    assert pipe(dict(cmd='model',n=len(body),binding=hashlib.sha256(body).hexdigest(),geo=model['cuts']['geo10'],q_cut=model['q_cut'],**pars),body)['ok']
                    osd=['C06','W+X','Z','mm',hashlib.sha256(loc.tobytes()).hexdigest()]
                    for name in ['geo10','support','section','loadplus','loadminus','drift']:
                        y=o['delta_mm'][rr] if name=='geo10' else c[name]
                        ix=list(range(40));random.Random(2026122507+g).shuffle(ix)
                        for j in ix:
                            row=int(rr[j]);packet=dict(cmd='case',value=y[j].tolist(),valid=o['valid'][row].tolist(),sigma=o['sigma_mm'][row].tolist(),
                                meta=osd,reference='independent_pair',reads=4*p,arithmetic='direct' if name=='geo10' else 'quadratic',test=False)
                            if j==ix[0] and name=='geo10':
                                bad=np.ones((p,2),bool);bad[0,1]=False
                                negative=[dict(valid=bad.tolist()),dict(value=y[j][:-1].tolist()),dict(sigma=[.2,.2]),
                                  dict(meta=osd[:4]+[hashlib.sha256(loc[::-1].tobytes()).hexdigest()]),dict(meta=['W+X','C06']+osd[2:]),
                                  dict(reads=4*p+1),dict(reference='shared_zero')]
                                for change in negative:
                                    assert 'reject' in pipe(dict(packet,test=True,**change))
                                assert pipe(dict(packet,test=True))['compatible']==1
                                control.append(dict(g=g,negative=len(negative),compat=1))
                            r=pipe(packet)
                            assert 'reject' not in r
                            lst.append(dict(g=g,row=row,condition=name,fold=fold[g],**r))
                    limit=max(limit,ps.memory_info().peak_wset)
                if g%5==4:print(g,len(lst),round(time.perf_counter()-start,2),flush=True)
            tail=pipe({'cmd':'end'});code=worker.wait(timeout=20)
            assert code==0 and len(lst)==tail['done']==len(G)*240 and tail['access_after']==ready0['access']
        except BaseException:
            if worker.poll() is None:worker.terminate()
            worker.wait(timeout=10)
            one(dest/'failed.json',dict(at=now(),exit=worker.returncode,rows=len(lst)))
            raise
    post=threadpoolctl.threadpool_info();assert all(t['num_threads']==1 for t in post)
    assert all(sha(A/n)==h for n,h in inputs.items())
    tab(dest/'answers.csv',lst)
    one(dest/'aux.json',dict(control=control,before=ready0,finished=tail,thread_pre=pre,thread_post=post,peak_mib=limit/2**20,
                   start=startwall,seconds=time.perf_counter()-start))
    one(dest/'receipt.json',dict(exit=code,n=len(lst),pilot=small,main=sha(dest/'answers.csv'),aux=sha(dest/'aux.json'),
                      freeze=sha(B/'freeze.json'),checks=sha(dest/'binding.json'),at=now()))
    if not small:ready(dest)
    print('success',key,len(lst),time.perf_counter()-start)
if __name__=='__main__':launch()
