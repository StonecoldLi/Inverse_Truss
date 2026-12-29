"""Cold, cumulative, successive queries. All measured strategies are FE methods.
Inputs are ready at the start, geometry assembly, solves and tables are timed.
The checker replays all data against reuse of the factor with new forces.
"""
from joint_time import hot_cache, members, base, stations, bridge, np, norm, table, sha, clock
from joint_cases import reference
from common import system, factor, exact, provenance, Path, ENGINE, assert_fresh, argparse, dump
from load_table import LoadTable
from time import perf_counter_ns
import gc
WIDTH=32
NB=32

def request(x,g,m):
    n=WIDTH*NB
    assert list(x['keys'])==['C06','WX']
    rng=np.random.default_rng(801901+100*int(g[1:])+m)
    ids=x['rank_R'];xyz=x['xyz_m']
    L=rng.uniform(.5,1.5,n)
    loss=rng.uniform(.0001,.25,(n,4));idx=rng.random((n,12)).argsort(axis=1)[:,:4].copy()
    bg=np.column_stack([np.ones(n),rng.uniform(-1.,1.,n)])
    center=rng.choice(ids,m or n,replace=not m)
    # The angle is continuous in the open-position experiment. Each menu shape is fixed.
    phi=rng.uniform(-np.pi,np.pi,len(center)) if not m else np.full(m,np.arctan2(.15,.45))
    slope=np.hypot(.15,.45)
    z=np.stack([slope*np.cos(phi),slope*np.sin(phi),-np.ones_like(phi)],axis=1)
    node=np.empty((len(center),8),int);load=np.empty((len(center),8,3))
    for j,a in enumerate(center):
        dist=norm(xyz[ids]-xyz[a],axis=1)
        k=np.argsort(dist,kind='stable')[:8];node[j]=ids[k]
        taper=1./(1.+dist[k]/max(dist[k].mean(),1.e-12))
        load[j]=1000.*taper[:,None]*z[j]/(taper.sum()*norm(z[j]))
    alt=rng.integers(0,m,n) if m else np.arange(n)
    nodes=node[alt];forces=load[alt]*L[:,None,None]
    assert abs(norm(forces,axis=2).sum(axis=1)-1000.*L).max()<1e-9
    assert len(np.unique(idx,axis=0))>500
    assert all(len(np.unique(q))==8 for q in node)
    save=dict(menu=np.array(m),center=center,azimuth_rad=phi,amp=L,loss=loss,idx=idx,base=bg,choice=alt,
              nodes_internal=node,load_N=load)
    sparse=[];coeff=[];F=None
    if m:
        B=np.zeros((m,x['xyz_m'].size))
        B.reshape(m,-1,3)[np.arange(m)[:,None],node]=load
        C=np.zeros((n,m+2));C[:,:2]=bg;C[np.arange(n),alt+2]=L
        F=np.vstack([x['F'],B])
        assert len(np.unique(B,axis=0))==m
    for j in range(0,n,WIDTH):
        sl=slice(j,j+WIDTH)
        sparse.append((nodes[sl],forces[sl],idx[sl],loss[sl],bg[sl],None,False))
        if m:coeff.append((C[sl],idx[sl],loss[sl],None,False))
    return save,sparse,coeff,F

def prepare(x,I,S,choice,F):
    if choice in ('R','H'):
        Y,sy=exact(x,x['F'],True)
        fn,U=hot_cache(x,sy,Y,I,S,choice)
        return fn,None
    s=system(x)
    tab=LoadTable(x,(*s,factor(s[-1])),I,S,F,choice=choice)
    return tab._solve,tab

def trial(x,I,S,choice,F,args,keep):
    t=perf_counter_ns();fn,tab=prepare(x,I,S,choice,F)
    times=[perf_counter_ns()-t];stored=[]
    for a in args:
        val=fn(*a)
        times.append(perf_counter_ns()-t)
        if keep:stored.append(val)
    assert len(val)==3
    if keep:
        assert all(np.isfinite(v).all() for k in stored for v in k)
        return np.array(times)*1.e-6,stored,tab
    return np.array(times)*1.e-6

def maxdiff(z,y):
    return np.max([[abs(a-b).max() for a,b in zip(u,v)] for u,v in zip(z,y)],axis=0)
def run(out,models,reps):
    assert_fresh(out);(out/'inputs').mkdir()
    rng=np.random.default_rng(42818);raw=[];checks=[];datasets=[];tm=clock()
    for g in models:
        x=bridge(g);I=members(x,g)[0]
        dims={'vertical8':stations(x,g,35,'Z')[:8],'xyz35':stations(x,g)}
        _,sy=exact(x,x['F'],True)
        for m in (0,8,32):
            design,sp,c,F=request(x,g,m)
            inp=out/'inputs'/(g+'_'+str(m)+'.npz')
            np.savez_compressed(inp,**design,members_internal=I,**dims)
            datasets.append(dict(g=g,menu=m,sha256=sha(inp),count=NB*WIDTH,
                 unique=int(len(np.unique(design['choice']))),first_distinct=int(len(np.unique(design['choice'][:WIDTH])))))
            for name,S in dims.items():
                tasks={'R':sp,'H':sp} if not m else {'loads':c,'stations':c,'cache':c}
                hdr=dict(g=g,menu=m,output=name,observed=len(S),batch=WIDTH)
                # Validate all values. Reassembly at the first time point; repeat for each output and menu.
                _,ref,_=trial(x,I,S,'R',None,sp,True)
                target=reference(x,x['F'],sy,I,S,tuple(q[:1] if q is not None else None for q in sp[0][:6]))
                for opt,args in tasks.items():
                    _,pred,lib=trial(x,I,S,opt,F,args,True)
                    gap=maxdiff(ref,pred)
                    other=maxdiff([target[:3]],[[r[:1] for r in pred[0]]])
                    checks.append(dict(**hdr,method=opt,n=NB*WIDTH,initial=gap[0],increment=gap[1],after=gap[2],
                             separate=max(other),passed=int(max(max(gap),max(other))<=1.e-11),
                             rhs=lib.rhs if lib else '',table_bytes=lib.table_bytes() if lib else ''))
                    del pred,lib
                table(out/'checks.csv',checks)
                # Cumulative, continuous requests. No reuse of a prepared method from the preceding trial.
                del ref
                gc0=gc.isenabled();gc.disable()
                try:
                    for j in range(reps):
                        for t,key in enumerate(rng.permutation(list(tasks)).tolist()):
                            elapsed=trial(x,I,S,key,F,tasks[key],False)
                            assert np.all(np.diff(elapsed)>0)
                            raw.extend(dict(**hdr,method=key,cycle=j+1,order=t+1,prefix=k,ms=v) for k,v in enumerate(elapsed))
                finally:
                    if gc0:gc.enable()
        table(out/'progress'/(g+'.csv'),[r for r in raw if r['g']==g])
        print(g,round(clock()-tm,1),flush=True)
    table(out/'raw.csv',raw);table(out/'checks.csv',checks);table(out/'input_hash.csv',datasets)
    provenance(out/'environment.json',[__file__,ENGINE/'load_table.py',ENGINE/'joint_load.py',
          ENGINE/'core.py',Path(__file__).with_name('joint_time.py')])
    print('Validated',sum(r['passed'] for r in checks),'of',len(checks),'runs.')
    assert all(z['passed'] for z in checks)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path);cli.add_argument('--models',nargs='+')
    cli.add_argument('--reps',type=int,default=7)
    a=cli.parse_args()
    if a.reps<7 and not a.models:cli.error('Use at least seven trials')
    run(a.out,a.models or base,a.reps)

