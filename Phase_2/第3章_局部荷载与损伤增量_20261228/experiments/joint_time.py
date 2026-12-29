"""Paired fixed-geometry tests with changing forces and stiffnesses.
All methods use the same nominal sparse factor and tabulated background responses.
R solves the new local force only, H uses station influence columns, I excites the input directions.
"""
from joint_cases import *
from timing import bench,info
from repeat import batchdata

def hot_cache(x,sy,Y,I,S,arm):
    """Common preparation, including responses of 12 candidate dipoles."""
    b,c,k,K,lu=sy
    f=x['free'];n=len(f);r=len(I);obs=len(S)
    A=member_rows(b,k,I)
    Hf=batches(lu,A.T.toarray())
    G=A@Hf;G=.5*(G+G.T);H=np.ascontiguousarray(Hf[S])
    bg=np.column_stack([Y[0][:,S],Y[1][:,I]/np.sqrt(k[I])])
    if arm=='R':
        def run(nodes,forces,idx,d,coeff,gravity,jac):
            # All queried nodes are distinct in the experiment.
            B=len(nodes);F=np.zeros((B,x['xyz_m'].size))
            F.reshape(B,-1,3)[np.arange(B)[:,None],nodes]=forces
            u=lu.solve(np.asfortranarray(F[:,f].T))
            V=np.column_stack([u[S].T,(A@u).T])
            if coeff is not None:V+=coeff@bg
            return condensed(G,H,V,None,idx,d,None,jac)
        return run,None
    U=np.zeros((x['xyz_m'].size,r+obs))
    if arm=='H':
        # Bounded scratch space even for many stations.
        U[f,obs:]=Hf
        for i in range(0,len(S),32):
            unit=unit_loads(n,S[i:i+32])
            U[f,i:i+unit.shape[1]]=lu.solve(unit)
    elif arm=='I':
        # Strong comparison when every load location has already been tabulated.
        for i in range(0,n,32):
            p=np.arange(i,min(n,i+32))
            u=lu.solve(unit_loads(n,p))
            U[f[p],:obs]=u[S].T
            U[f[p],obs:]=(A@u).T
    else:raise KeyError(arm)
    index=U.reshape(-1,3,U.shape[1])
    def run(nodes,forces,idx,d,coeff,gravity,jac):
        V=np.einsum('brj,brjk->bk',forces,index[nodes])
        if coeff is not None:V+=coeff@bg
        return condensed(G,H,V,None,idx,d,None,jac)
    return run,U

def run(out,which,reps,short):
    assert_fresh(out);start=clock();rng=np.random.default_rng(62901);allrows=[];checks=[];store=[]
    for g in which:
        assert g in base
        x=bridge(g);I=members(x,g)[0];Y,sy=exact(x,x['F'],True)
        for output,S in [('vertical8',stations(x,g,35,'Z')[:8]),('xyz35',stations(x,g))]:
            h=info(g,'joint','setup',1,4,output)
            cache={arm:(lambda a=arm:hot_cache(x,sy,Y,I,S,a)) for arm in ('R','H','I')}
            calls={k:f() for k,f in cache.items()};U=calls['H'][1];V=calls['I'][1]
            diff=norm(U-V)/norm(U);assert diff<1.e-8
            store.append(dict(**context(g),output=output,ndof=len(x['free']),measure=len(S),cache_bytes=U.nbytes,
                       rel=diff,peak=abs(U-V).max()))
            bench(cache,h,rng,allrows,reps=max(1,reps),target=.002)
            for kind,mode,args in design(g,x):
                if mode=='G' or (output=='xyz35' and kind!='patch'):continue
                for batch in (1,32):
                    nodes,p,idx,d,c,w=[v[:batch] if v is not None else None for v in args]
                    assert all(len(np.unique(n))==len(n) for n in nodes) and w is None
                    for jac in (False,True):
                        meta=info(g,kind+'_'+mode+('_J' if jac else ''),'query',batch,4,output)
                        fns={arm:(lambda fn=value[0]:fn(nodes,p,idx,d,c,None,jac)) for arm,value in calls.items()}
                        ref=fns['R']()
                        for key in ('H','I'):
                            pred=fns[key]();e=[abs(u-v).max() for u,v in zip(ref,pred)]
                            assert max(e)<1e-11,(g,meta,key,e)
                            checks.append(dict(**meta,method=key,obs=len(S),before_m=e[0],delta_m=e[1],after_m=e[2],jac_m=e[3] if jac else None))
                        # I and H use exactly the same query implementation and array layouts.
                        bench({k:fns[k] for k in ('R','H')},meta,rng,allrows,reps=reps,target=.003)
            del calls,U,V,cache,fns
            print(g,output,round(clock()-start,1),flush=True)
        table(out/'partial'/(g+'.csv'),[v for v in allrows if v['g']==g])
    table(out/'raw.csv',allrows);table(out/'checks.csv',checks);table(out/'cache.csv',store)
    provenance(out/'environment.json',[__file__,ENGINE/'joint_load.py',Path(__file__).with_name('joint_cases.py'),Path(__file__).with_name('timing.py')])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path);cli.add_argument('--models',nargs='+')
    cli.add_argument('--reps',type=int,default=7)
    a=cli.parse_args()
    if a.reps<7 and not a.models:cli.error('At least seven trials required')
    run(a.out,a.models or base,a.reps,False)

