"""Same-request timings. All structured preparations charged to new geometry. One thread CPU FP64."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forward import *
from physical import build_basis
from graphnet import prepare,torch,tensorize,to_t,LinearGraph
import tempfile,platform,scipy,scipy.linalg,gc
from time import perf_counter as now
sys.path.insert(0,str(S/'03'))
import model03 as legacy
ARMS=('fe','b11','gnn','v4','v64','learned')
def data(t):
    r=next(r for r in devbook() if r['tag']==t)
    x,ids,keys,Y=devget(r);F,C=basic(x)
    ids={k:v.astype(np.int64) for k,v in ids.items() if k in ('node_ids','member_ids')}
    return Case(dict(x,F=F),ids,coeffs()[0],keys[:30],C,{},None,{}),[q[:30] for q in Y]
def setup(x,a,net):
    if a=='fe':
        solver=LinearFE(x);return solver.solve
    if a=='b11':
        G=legacy.graph(x)
        return lambda F:legacy.prediction(x,G,F,net)
    if a=='gnn':
        # Cache structural tensors and static embeddings. Identical load propagation to graphnet.py.
        t=tensorize(prepare(x))
        encoded=net.encode(t)
        class Structure:
            def __getattr__(self,key):return getattr(net,key)
            def encode(self,*_):return encoded
        proxy=Structure()
        def predict(F):
            p=LinearGraph.forward(proxy,t,to_t(F.reshape(1,len(F),-1,3)))
            U,N,R=[q[0].numpy().reshape(len(F),-1) for q in p]
            return [U[:,x['free']],N,R[:,x['fixed']]]
        return predict
    sys0=system(x);bf,bc,k,K=sys0
    V=build_basis(x,sys0,dict(v4='V4',v64='V64',learned='Learned')[a],net)
    Q,R=np.linalg.qr(V,mode='reduced')
    if min(abs(R.diagonal()))<1e-12*norm(R):raise ValueError('rank failure')
    H=Q.T@(K@Q);L=scipy.linalg.lu_factor(H)
    def estimate(F):
        U=Q@scipy.linalg.lu_solve(L,Q.T@F[:,x['free']].T)
        return from_u(x,F,U.T,bf,bc,k)
    return estimate
def run(c,Y,a,w,resp_check=False):
    start=now();x=c.x
    runner=setup(x,a,w)
    t0=now();P=runner(x['F'])
    t1=now();Z=combine(c.C,P)
    t2=now();flags=audit_response(c,Z,a)
    end=now()
    err=numeric(Y,Z)
    compare=0
    if resp_check:
        # Different call schedule through the CLI and all 30 RHS solved directly.
        T=solve(c.actual(),a,w)
        compare=max(relative(p,q,fl) for p,q,fl in zip(T,Z,FLOOR))
        assert compare<1e-9,(a,compare)
    return dict(setup_ms=(t0-start)*1000,solve8_ms=(t1-t0)*1000,combine_ms=(t2-t1)*1000,
          review_ms=(end-t2)*1000,cold_core_ms=(t2-start)*1000,cold_ms=(end-start)*1000,warm_core_ms=(t2-t0)*1000,warm_ms=(end-t0)*1000,
          E=err['E'].mean(),joint=int(err['joint'].sum()),direct_crosscheck=compare if resp_check else '',queue=flags['priority'].sum())
def single(c,ids):
    # 24 distinct states under C06. The healthy solve and factorization are charged once to rank1.
    c=Case(c.x,c.ids,c.basic,[c.names[5]],c.C[5:6],c.desc,c.gravity,{})
    x=dict(c.x,F=c.C@c.x['F'])
    single=Case(x,c.ids,c.names,c.names,np.ones((1,1)),{},None,{})
    lst=[change(single,int(u),.1) for u in ids]
    assert len(lst)==24 and len(set(ids))==24
    t0=now();full=[LinearFE(s.x).solve(s.x['F']) for s in lst];t1=now()
    system0=LinearFE(x);y=system0.solve(x['F']);t2=now()
    fast=[system0.single(single,s,y)[0] for s in lst];t3=now()
    e=max(relative(q,b,r) for p,d in zip(fast,full) for q,b,r in zip(p,d,FLOOR));assert e<1e-9
    return dict(n=24,full_ms=(t1-t0)*1e3,base_ms=(t2-t1)*1e3,update_ms=(t3-t2)*1e3,rank1_ms=(t3-t1)*1e3,diff=e)
def disk(t,a,w):
    path=DEMO/(t+'.json')
    with tempfile.TemporaryDirectory(dir=EVAL,prefix='temporary_benchmark_') as folder:
        s=now();case=parse(path);t0=now();res=run_case(case,a,w)
        t1=now();export(Path(folder),case,res,a,11,path);t2=now()
        return dict(input_ms=(t0-s)*1000,compute_ms=(t1-t0)*1000,write_ms=(t2-t1)*1000,all_ms=(t2-s)*1000,
            bytes=sum(p.stat().st_size for p in Path(folder).iterdir()))
@torch.no_grad()
def main():
    rng=np.random.default_rng(31109);begin=now()
    weights0={};startup={}
    for a in ARMS:
        t=now();weights0[a]=weights(a);startup[a]=(now()-t)*1e3
    tags=[r['tag'] for r in devbook()]
    tasks={t:data(t) for t in tags}
    pilots=[]
    for a in ARMS:
        t='dev_F1_S3_01';pilots.append(run(*tasks[t],a,weights0[a],True))
    # Timing in separate randomized blocks. First pass cross-check paired outputs outside timed region.
    rows=[];n=7
    for trial in range(n):
        for t in rng.permutation(tags):
            c,Y=tasks[t]
            h=dict(**meta(t),trial=trial,bars=len(c.x['area_m2']),nodes=len(c.x['xyz_m']))
            for a in rng.permutation(ARMS):
                rows.append(dict(**h,arm=a,**run(c,Y,a,weights0[a],trial==0)))
        print('timed',trial+1,'elapsed',round(now()-begin,1),flush=True)
        table(EVAL/'timing.csv',rows)
    ps=defaultdict(list)
    for r in read(GRAD/'pairs.csv'):
        if r['range']!='history':ps[r['tag']]+=[r['id1'],r['id2']]
    si=[]
    for trial in range(7):
        for t in rng.permutation(list(ps)):si.append(dict(tag=t,trial=trial,**single(tasks[t][0],ps[t])))
    table(EVAL/'time_damage.csv',si)
    runs=[]
    for t in ['dev_C1_S1_01','dev_F1_S3_01','dev_F1_S5_02']:
        for trial in range(3):
            for a in rng.permutation(ARMS):
                runs.append(dict(tag=t,trial=trial,arm=a,**disk(t,a,weights0[a])))
        table(EVAL/'time_files.csv',runs)
        print(t,'disk complete',flush=True)
    dump(EVAL/'time_info.json',dict(seconds=now()-begin,thread_count=torch.get_num_threads(),seed=11,repeat=n,disk_repeat=3,random_order=31109,
        cpu=platform.processor(),os=platform.platform(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,
        import_excluded=True,weight_load_ms=startup,mode='CPU FP64, one thread',bytes_written=sum(a['bytes'] for a in runs)))
if __name__=='__main__':main()
