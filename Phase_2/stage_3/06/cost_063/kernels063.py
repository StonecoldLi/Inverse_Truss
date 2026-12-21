"""Input-only CPU/FP64 deployment. Cache only structure-dependent operators and fixed weights."""
import sys,os
from pathlib import Path
from time import perf_counter_ns as tick
P=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path[:0]=[str(P.parent),str(P.parent/'hard_B')]
from base06 import b,np,norm,sp,ROOT,ST,A,D,read,js,sha,save,dump,table,seeds,Q,floors,templates
import hard06 as h
from scipy.sparse.linalg import splu
from itertools import product
tags=[f'dev_F1_S{i}_01' for i in range(1,6)]+['dev_C1_S5_01','dev_C2_S5_01']
methods=('lu','direct','hard','potential')
works=('c06','all')
routes=('full','basis')
def gate():
    d=js(P/'inputs_gate.json')
    assert d['passed'] and d['tags']==tags and d['combos']==templates
    for name,digest in d['csv_sha'].items():
        assert sha(P/(name+'.csv'))==digest
    for r in read(P/'input_manifest.csv'):
        for name in ['geom','basis',*works]:
            assert sha(P/'inputs'/r['tag']/(name+'.npz'))==r[name+'_sha']
def deploy(m,s):
    return P/f'deploy/{m}_{s}.npz'
def weights():
    out=[]
    dr={int(r['seed']):(D/r['weights']).resolve() for r in read(D/'direct_heads.csv') if r['preferred']=='1'}
    for r in read('energy_062/weights.csv'):
        m,s=r['method'],int(r['seed'])
        assert (r['step'],r['index0'],r['slots'],r['distribution'])==('20000','199','H+','S')
        assert r['lambda_value']==dict(direct='',hard='0',potential='0.001')[m]
        p=(ROOT/r['weights']).resolve()
        if m=='direct':assert p==dr[s]
        assert sha(p)==r['sha256']
        keys=[f'w{i}' for i in (range(9) if m=='direct' else h.WIDS)]
        dest=deploy(m,s)
        t=tick()
        with np.load(p,allow_pickle=False) as z:
            w={k:z[k][199].copy() for k in keys}
        assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in w.values())
        b.pack(dest,**w)
        ms=(tick()-t)/1e6
        out.append(dict(**r,deploy_sha=sha(dest),deploy_bytes=dest.stat().st_size,extract_write_ms=ms))
    assert len(out)==9 and {(r['method'],int(r['seed'])) for r in out}==set(product(methods[1:],seeds))
    if not (P/'deploy.csv').exists():table(P/'deploy.csv',out)
    for r,d in zip(out,read(P/'deploy.csv'),strict=True):
        assert all(str(v)==d[k] for k,v in r.items() if k!='extract_write_ms')
def banks(x,k):
    """Factor 03/model03.features into static CSR kernels and force-dependent propagation.
    4x4 oriented edge blocks sorted by row/column once to build the same CSR."""
    xyz=x['xyz_m'];n=len(xyz)
    i,j=x['connectivity'].T
    e=(xyz[j]-xyz[i])/x['length_m'][:,None]
    scale=k.mean();ratio=k/scale
    mask=np.zeros(n*3);mask[x['fixed']]=1
    support=mask.reshape(n,3)
    pos=2*(xyz-xyz.min(0))/np.maximum(np.ptp(xyz,axis=0),1e-9)-1
    a,y,z=pos.T
    top=np.zeros(n);top[np.unique(x['connectivity'][x['member_role']=='upper_chord'])]=1
    src=np.r_[i,j];dst=np.r_[j,i]
    perm=np.lexsort((src,dst))
    deg=np.bincount(dst,minlength=n)
    ptr=np.r_[0,deg.cumsum()].astype(np.int32);cols=src[perm].astype(np.int32)
    dg=np.sqrt(deg[i]*deg[j])
    eye=np.eye(3);ee=e[:,:,None]*e[:,None,:]
    ops=[]
    for c in range(b.K):
        mode=c%4;g=c//4
        s=(1.,.6,-.35,.25)[mode]
        axis=np.array([[0,0,1],[1,0,0],[0,1,0],[0,0,1.]])[g]
        factor=1+(.0,.25,-.25,.35)[mode]*z+.12*(a*a+y*y-1)*g/3+.15*(top-.5)*g
        w=(ratio**(0,.5,1,-.5)[g])/dg
        block=np.empty((len(i),4,4))
        block[:,:3,:3]=(1.,.2,.45,-.1)[mode]*eye+(0.,1.7,-1.2,2.)[mode]*ee
        block[:,3,3]=(.65,.85,-.6,.55)[mode]
        block[:,3,:3]=e*(.1+.15*g)
        block[:,:3,3]=e*(.15+.14*mode)
        block*=w[:,None,None]
        rev=block.copy();rev[:,3,:3]*=-1;rev[:,:3,3]*=-1
        diagonal=np.ones((n,4))*s
        diagonal[:,:3]*=(1-.4*support)
        diagonal[:,3]+=.08*z
        edge=np.concatenate((block,rev))
        M=sp.bsr_matrix((edge[perm],cols,ptr),shape=(4*n,4*n)).tocsr()
        M.eliminate_zeros()
        ops.append((axis,factor,M,diagonal))
    return ops,z,support,e,ratio,scale
def features(x,F,cache,direct):
    ops,z,support,e,ratio,scale=cache
    n=len(z);m=len(F);i,j=x['connectivity'].T
    Z=np.zeros_like(F);Z[:,x['free']]=F[:,x['free']]
    Z=Z.reshape(m,n,3)
    U=[];N=[];T=[]
    for c,(axis,factor,M,diagonal) in enumerate(ops):
        v4=np.empty((n,4,m))
        v4[:,:3,:]=(Z*factor[None,:,None]).transpose(1,2,0)
        v4[:,3,:]=(Z@axis).T*factor[:,None]
        for _ in range(b.H):
            v4=(M@v4.reshape(4*n,m)).reshape(n,4,m)+diagonal[:,:,None]*v4
            v4*=.68
        v=v4[:,:3].transpose(2,0,1)
        U.append((v*(1+.25*z[:,None])).reshape(m,-1)[:,x['free']]*(4/scale))
        if direct:
            T.append((v*(-1-.2*support)).reshape(m,-1)[:,x['fixed']])
            edge_head=np.einsum('emd,md->em',v[:,j]-v[:,i],e)
            edge_head+=(v4[i,3]+v4[j,3]).T*(.06*(c//4))*(e[:,2]**2+.15)
            N.append(edge_head*ratio)
    return [np.stack(t,axis=2) for t in ((U,N,T) if direct else (U,))]
def predict(net,F):
    x,G,W=net.x,net.G,net.W
    L=features(x,F,net.ops,net.m=='direct')
    if net.m=='direct':return b.prediction(x,G,F,W,features0=L)
    ab,_=h.coeff(W,b.o.code(G,F),np.broadcast_to(G['g'],(len(F),len(G['g']))))
    return ab[:,:54]@G['U'].T+np.einsum('ijk,ik->ij',L[0],ab[:,54:])

parts=['lookup','geom_io','weights_io','assembly','factor','graph','load_io','transfer','solve','infer','recovery','combine']
class Static:
    def __init__(self,tag,m,s,d):
        t=tick()
        self.m=m
        x=self.x=b.load(P/f'inputs/{tag}/geom.npz')
        d['geom_io_ms']=(tick()-t)/1e6
        t=tick()
        k=x['E_Pa']*x['area_m2']/x['length_m']
        if m!='direct':
            B=b.o.incidence(x)
            Bf=B[:,x['free']];self.Bct=B[:,x['fixed']].T.tocsr()
            self.An=sp.diags(k)@Bf
            if m=='lu':
                K=(Bf.T@self.An).tocsc()
        d['assembly_ms']=(tick()-t)/1e6
        if m=='lu':
            t=tick()
            self.lu=splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True,'Equil':False})
            d['factor_ms']=(tick()-t)/1e6
            d['factorizations']+=1
        else:
            t=tick()
            w=b.load(deploy(m,s))
            self.W=[w[f'w{i}'] for i in (range(9) if m=='direct' else h.WIDS)]
            d['weights_io_ms']=(tick()-t)/1e6
            t=tick()
            self.G=b.o.graph(dict(x,H__E=x['E_Pa'],H__A=x['area_m2']),k,heads=m=='direct')
            self.ops=banks(x,k)
            d['graph_ms']=(tick()-t)/1e6
def request(tag,m,s,work,route,cache=None):
    """CPU call. No references, scores, intermediate activations or previous solutions in cache."""
    d={p+'_ms':0. for p in parts}
    d.update(factorizations=0,solve_calls=0,infer_calls=0,setup_ms=0.,hit=0)
    t0=t=tick()
    key=(tag,m,s)
    obj=None if cache is None else cache.get(key)
    d['lookup_ms']=(tick()-t)/1e6
    if obj is None:
        t=tick()
        obj=Static(tag,m,s,d)
        if cache is not None:cache[key]=obj
        d['setup_ms']=(tick()-t)/1e6
    else:d['hit']=1
    x=obj.x
    t=tick()
    inputs=b.load(P/'inputs'/tag/(('basis' if route=='basis' else work)+'.npz'))
    F=inputs['F']
    if route=='basis':
        C=inputs['C'] if work=='all' else inputs['C'][5:6]
    d['load_io_ms']=(tick()-t)/1e6
    t=tick()
    if m=='lu':
        u=obj.lu.solve(np.asfortranarray(F[:,x['free']].T)).T
        d['solve_ms']=(tick()-t)/1e6
        d['solve_calls']+=1
    else:
        raw=predict(obj,F)
        d['infer_ms']=(tick()-t)/1e6
        d['infer_calls']+=1
        if m=='direct':Y=raw
        else:u=raw
    if m!='direct':
        t=tick()
        N=(obj.An@u.T).T
        Y=[u,N,(obj.Bct@N.T).T-F[:,x['fixed']]]
        d['recovery_ms']=(tick()-t)/1e6
    if route=='basis':
        t=tick()
        Y=[C@a for a in Y]
        d['combine_ms']=(tick()-t)/1e6
    d['e2e_ms']=(tick()-t0)/1e6
    d.update(rhs=len(F),responses=len(Y[0]),io_ms=sum(d[k+'_io_ms'] for k in ('geom','weights','load')))
    return Y,d

