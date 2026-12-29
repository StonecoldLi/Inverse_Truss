"""Randomized, paired in-memory timings. Call under a quiet single-CPU-thread environment."""
from bridge import *
import gc,platform,datetime
from time import perf_counter_ns as tick
from repeat import Library,Measurement,coordinates,contract
from graph_filter import GraphFilter,load_bank,cycles
from main_load import inputs
def bench(arms,hdr,rng,records,reps=7,target=0.002,maxrep=1024):
    counts={}
    for name,fn in arms.items():
        fn()
        t0=tick();fn()
        counts[name]=max(1,min(maxrep,int(np.ceil(target*1e9/max(1,tick()-t0)))))
    enabled=gc.isenabled();gc.disable()
    try:
        for j in range(reps):
            for order,i in enumerate(rng.permutation(len(arms))):
                key=list(arms)[i];fn=arms[key];n=counts[key]
                t0=tick()
                for k in range(n):fn()
                dt=tick()-t0
                records.append(dict(**hdr,method=key,cycle=j+1,order=order+1,repeats=n,ns=dt,ms=dt/n/1e6))
    finally:
        if enabled:gc.enable()
def info(g,scenario,stage,batch=1,rank=0,output='all'):
    return dict(**context(g),scenario=scenario,stage=stage,batch=batch,rank=rank,output=output)
class LocalReassembly:
    """Strong direct baseline: reusable scatter pattern, only r bars edited each call.
    Kept diagonals/explicit zeros are needed if nominal entries cancel.
    """
    def __init__(self,x,sy,Y,I):
        b,c,k,K,lu=sy
        self.n=len(x['free']);self.K=K.copy()
        self.b=b;self.c=c;self.k=k;self.I=I;self.q=Y[1][:,I].T.copy()
        self.t=[];self.loads=[]
        it=[]
        for i in I:
            z=b.getrow(i);z.eliminate_zeros()
            f=z.indices;u=z.data;ii=np.repeat(f,len(f));jj=np.tile(f,len(f))
            it.append((f,u,ii,jj,(u[:,None]*u).ravel()*k[i]))
        # The structural union used for a changed state is independent of d.
        v=self.K.tocoo();rr=np.concatenate([v.row]+[h[2] for h in it]);cc=np.concatenate([v.col]+[h[3] for h in it])
        self.K=sp.coo_matrix((np.r_[v.data,np.zeros(len(rr)-len(v.row))],(rr,cc)),shape=K.shape).tocsc()
        self.K.sort_indices()
        for f,u,ind,jd,coef in it:
            loc=np.array([self.K.indptr[j]+np.searchsorted(self.K.indices[self.K.indptr[j]:self.K.indptr[j+1]],i) for i,j in zip(ind,jd)],int)
            assert np.array_equal(self.K.indices[loc],ind)
            self.t.append((loc,coef))
            self.loads.append((f,u[:,None]*self.q[len(self.loads)]))
    def run(self,idx,d,S=None,full=False):
        out=[]
        for ids,vals in zip(idx,d):
            a=self.K.data.copy()
            rhs=np.zeros((self.n,self.q.shape[1]),order='F')
            for j,v in zip(ids,vals):
                p,w=self.t[j];a[p]-=v*w
                f,n=self.loads[j];rhs[f]+=v*n
            new=sp.csc_matrix((a,self.K.indices,self.K.indptr),shape=self.K.shape,copy=False)
            lu=splu(new,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
            u=lu.solve(rhs)
            if full:
                dn=(self.b@u)*self.k[:,None]
                dn[self.I[ids]]-=vals[:,None]*(dn[self.I[ids]]+self.q[ids])
                out.append((u.T,dn.T,(self.c.T@dn).T))
            else:out.append(u[S].T)
        if full:return [np.stack(r) for r in zip(*out)]
        return np.stack(out)
def reconstruct(lib,idx,d,sy):
    b,c,k=sy[:3];I=lib.I
    a=coordinates(lib.S,lib.q,idx,d)
    u=contract(lib.W,idx,a)
    n=(b@u.reshape(-1,b.shape[1]).T).T
    n=(n*k).reshape(len(idx),a.shape[2],len(k))
    n[np.arange(len(idx))[:,None],:,I[idx]]-=np.sqrt(k[I[idx]])[:,:,None]*a
    r=(c.T@n.reshape(-1,len(k)).T).T
    return [u,n,r.reshape(len(idx),a.shape[2],c.shape[1])]
def update(g,x,sy,Y,rs,checks,rng,reps):
    s=stations(x,g);I=members(x,g)[0]
    # Fair comparison: same candidates, two given force rows and nominal factor.
    init={'scatter':lambda:LocalReassembly(x,sy,Y,I),'fullU':lambda:Library(x,sy,Y,I),
             'selected':lambda:Library(x,sy,Y,I,s),'fullUNR':lambda:Library(x,sy,Y,I,full=True)}
    a,z,sub,full=[v() for v in init.values()]
    bench(init,info(g,'state','setup'),rng,rs,reps)
    trial=np.random.default_rng(8090+int(g[1:]))
    for r in (1,2,4):
        J=np.array([trial.choice(len(I),size=r,replace=False) for i in range(32)])
        D=trial.uniform(.0001,.25,J.shape)
        for m in [1,32]:
            h=J[:m];d=D[:m]
            # All timings use validated inputs, no external ID translation or file output.
            select={'refactor':lambda:a.run(h,d,s),
                    'fullU_then_select':lambda:z._batch(h,d)[:,:,s],
                    'fullU_select_first':lambda:contract(z.W[:,s],h,coordinates(z.S,z.q,h,d)),
                    'fullU_gather':lambda:coordinates(z.S,z.q,h,d).swapaxes(1,2)@z.W[h[:,:,None],s[None,None,:]],
                    'FE_selected':lambda:sub._batch(h,d)}
            each={'refactor':lambda:a.run(h,d,full=True),'FE_recover':lambda:reconstruct(z,h,d,sy),
                  'FE_fulltable':lambda:full._batch(h,d)}
            for out,methods in [('obs',select),('UNR',each)]:
                name=info(g,'state','query',m,r,out)
                if m==32:
                    ref=methods['refactor']()
                    def fields(v):return [v] if out=='obs' else v
                    for k,f in methods.items():
                        if k=='refactor':continue
                        pred=f()
                        err=[relative(u,v) for u,v in zip(fields(pred),fields(ref))]
                        absolute=[abs(u-v).max() for u,v in zip(fields(pred),fields(ref))]
                        assert max(err)<1e-8 and absolute[0]<1.e-12,(g,k,err,absolute)
                        checks.append(dict(**name,method=k,max_rel=max(err),max_abs_u=absolute[0],
                                 max_abs_N=absolute[1] if len(err)>1 else None,max_abs_R=absolute[2] if len(err)>1 else None,
                                 selected_bytes=sub.bytes(),full_U_bytes=z.bytes(),full_UNR_bytes=full.bytes(),obs_size=len(s)))
                bench(methods,name,rng,rs,reps)
def moving(g,x,sy,Y,rs,checks,rng,reps):
    s=stations(x,g,35,'Z')[:8];f=x['free'];lu=sy[-1]
    pr=Measurement(x,lu,s)
    bench({'adjoint':lambda:Measurement(x,lu,s)},info(g,'moving','setup'),rng,rs,reps)
    trial=np.random.default_rng(9020+int(g[1:]))
    # Chosen from nodes with free z; partially restrained components permitted.
    nodes=trial.choice(x['rank_R'],size=64,replace=True);L=trial.normal(size=(64,3))
    L*=1000/norm(L,axis=1)[:,None]
    def fe(V):return lu.solve(np.asfortranarray(V[:,f].T))[s].T
    def make(q,r):
        V=np.zeros((len(q),x['xyz_m'].size))
        V.reshape(len(q),-1,3)[np.arange(len(q)),q]=r
        return V
    for n in (1,64):
        q=nodes[:n];r=L[:n];V=make(q,r)
        arms={'point_FE':lambda:fe(make(q,r)),'point_adjoint':lambda:pr._points(q,r),
              'dense_FE':lambda:fe(V),'dense_adjoint':lambda:pr.dense(V)}
        ref=arms['dense_FE']()
        h=info(g,'moving','query',n,0,'vertical8')
        for k,fn in arms.items():
            val=fn();err=relative(val,ref)
            assert err<1.e-8 and abs(val-ref).max()<=1.e-12
            checks.append(dict(**h,method=k,max_rel=err,max_abs_u=abs(val-ref).max(),obs_size=len(s),selected_bytes=pr.full.nbytes))
        bench(arms,h,rng,rs,reps)


def field(g,net,coef,coeff,rs,checks,rng,reps):
    from augmented import prepare_aug
    from enrich import probebasis,extend_base
    from bounded import prepare,spectral_check
    from model_io import LinearFE
    tag=BR[g]['tag']
    x,A,names=inputs(tag,INPUT/'complex')
    F=A[:30];B=x['base8'];L=A[np.r_[42:46,54:66]]
    assert relative(coeff@B,F)<1e-12
    ref=LinearFE(x);Yb=ref.solve(B)
    aug,_=prepare_aug(x)
    op=GraphFilter(x)
    wb=jread(RES/'bounded/bounded.json')['weights']
    low=prepare(x)[0]
    sm=extend_base(op)
    def cyc(o,V,r):return next(cycles(o,V,coef,(r,)))[1]
    def cg(o,V):return next(o.pcg(V,[96]))[1]
    def gnn(V):return solve(dict(x,F=V),'gnn',net)
    def warm_low():
        # Additional setup comparisons (structure and bases only). Checked separately.
        return {'FE':lambda:LinearFE(x),'Aug':lambda:prepare_aug(x),
            'Probe':lambda:probebasis(x),'ProbeG':lambda:probebasis(x,net=net),
            'Band':lambda:prepare(x),'Band_certificate_only':lambda:spectral_check(low)}
    bench(warm_low(),info(g,'field','setup',1,0,'UNR'),rng,rs,reps)
    def before(V):
        return {'FE':lambda:LinearFE(x).solve(V),'Aug':lambda:prepare_aug(x)[0](V),
                'F24':lambda:GraphFilter(x).predict(V,coef),'F24x4':lambda:cyc(GraphFilter(x),V,4),
                'CG96':lambda:cg(GraphFilter(x),V),'GNN11':lambda:gnn(V),
                'Probe':lambda:probebasis(x).predict(V,coef)}
    def after(V):
        return {'FE':lambda:ref.solve(V),'Aug':lambda:aug(V),
                'F24':lambda:op.predict(V,coef),'F24x4':lambda:cyc(op,V,4),
                'CG96':lambda:cg(op,V),'Probe':lambda:sm.predict(V,coef),'Probe2':lambda:cyc(sm,V,2),
                'Band':lambda:low.predict(V,wb),'Band2':lambda:next(cycles(low,V,wb,(2,)))[1]}
    def comb(methods):
        return {k+'_8':(lambda fn=v:combine(coeff,fn())) for k,v in methods.items()}
    # CG is not a fixed linear operator; projecting 8 results is a separate method.
    for name,V in [('regular',F),('local',L)]:
        truth=ref.solve(V)
        for mode,fns in [('cold',before),('warm',after)]:
            if name=='regular':
                arms=comb(fns(B));arms['FE_direct']=fns(V)['FE']
                if mode=='warm':arms['cached8']=lambda:combine(coeff,Yb)
            else:arms=fns(V)
            h=info(g,name,mode,len(V),0,'UNR')
            for k,fn in arms.items():
                z=fn();a=numeric(truth,z)
                checks.append(dict(**h,method=k,joint=sum(a['joint']),E=a['E'].mean(),max_rel=max(max(a[b]) for b in 'uNR')))
            bench(arms,h,rng,rs,reps)
def run(out,mode,reps=7,models=None):
    assert_fresh(out);start=clock();subdir=out/'per_structure'
    subdir.mkdir()
    assert all(os.getenv(k)=='1' for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'])
    if mode=='field':
        net=weights('gnn',11);co=load_bank(RES/'fit/filters.json')[24];coeff=parse(INPUT/'dev_C1_S5_02.json').C
        import torch
        assert torch.get_num_threads()==1
    if models is None:models=list(BR) if mode=='state' else list(BR)[:30]
    meta=dict(mode=mode,reps=reps,models=models,seed='51900 + model number',
              started=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
              cpu=platform.processor(),nCPU=os.cpu_count(),computer_time='Beijing local')
    dump(out/'protocol.json',meta)
    res=[];acc=[]
    for g in models:
        t=clock();rs=[];check=[]
        rng=np.random.default_rng(51900+int(g[1:]))
        if mode=='field':field(g,net,co,coeff,rs,check,rng,reps)
        else:
            x=bridge(g);Y,sy=exact(x,return_lu=True)
            bench({'FE0':lambda:exact(x,return_lu=True)},info(g,mode,'nominal'),rng,rs,reps)
            if mode=='state':update(g,x,sy,Y,rs,check,rng,reps)
            else:moving(g,x,sy,Y,rs,check,rng,reps)
        table(subdir/(g+'_raw.csv'),rs);table(subdir/(g+'_quality.csv'),check)
        res+=rs;acc+=check
        print(mode,g,round(clock()-t,3),len(rs),round(clock()-start,2),flush=True)
    table(out/'raw.csv',res);table(out/'quality.csv',acc)
    provenance(out/'environment.json',[__file__,ENGINE/'repeat.py',ENGINE/'graph_filter.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=['state','moving','field']);cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--reps',type=int,default=7);cli.add_argument('--models',nargs='+',default=None)
    args=cli.parse_args();run(args.out,args.mode,args.reps,args.models)

