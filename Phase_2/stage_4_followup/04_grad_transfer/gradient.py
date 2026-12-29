"""All-member first variations at the fixed C06 vertical observation.
beta_i = relative axial stiffness change. M keeps F; G also changes bare-bar weight.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
from physical import *
from graphnet import prepare,tensorize,getmodel,predict,to_t
from torch.utils.checkpoint import checkpoint
from variable import with_stiffness
def ten(x):return torch.as_tensor(np.array(x,copy=True),dtype=torch.float64)
def ind(x):return torch.as_tensor(np.array(x,copy=True),dtype=torch.long)
def mass(x):return x['length_m']*x['area_m2']*7850*9.81
def weight_part(x,dual):
    flat=np.zeros(x['xyz_m'].size);flat[x['free']]=dual
    return -mass(x)*flat[3*x['connectivity']+2].sum(1)/2
def df_for(x,beta):
    # beta is a general vector. Positive beta increases mass when G is active.
    return np.bincount((3*x['connectivity']+2).ravel(),weights=np.repeat(-mass(x)*beta/2,2),minlength=x['xyz_m'].size)
def changed(x,i,d=.1):
    y=dict(x);y['area_m2']=x['area_m2'].copy();y['area_m2'][i]*=1-d
    Y=x['F'][0];Z=Y.copy();Z[3*x['connectivity'][i]+2]+=d*mass(x)[i]/2
    y['F']=np.stack([Y,Z]);return y
def direct_grad(x,m,bf,bc,k,K,lu,V=None):
    vec=np.zeros(K.shape[0]);vec[m]=1.
    L=np.column_stack((x['F'][0,x['free']],vec))
    if V is None:u,w=lu.solve(L).T
    else:
        Q=orth(V);u,w=(Q@np.linalg.solve(Q.T@(K@Q),Q.T@L)).T
    N=k*(bf@u);gm=-N*(bf@w)
    return u[m],gm,gm+weight_part(x,w)
def rank_batch(x,i,bf,bc,k,K,lu,base,d=.1):
    # Fixed external load and area-dependent gravity solved together. Returns exact U,N,R and change.
    Y=base;z=changed(x,i,d);F=z['F']
    b=bf.getrow(i).toarray().ravel();f=x['free']
    v,h=lu.solve(np.stack([b,F[1,f]-F[0,f]],axis=1)).T
    chi=k[i]*(b@v);den=1-d*chi
    if not den>0:raise ValueError('loss of positive definiteness in single-member update')
    du=d*Y[1][0,i]*v/den
    delta=np.stack((du,du+h+d*k[i]*(b@h)*v/den))
    kd=k.copy();kd[i]*=1-d
    result=from_u(z,F,Y[0]+delta,bf,bc,kd)
    return result,delta,chi
def data_grad(x,m,net):
    data=tensorize(prepare(x));k=data['k'].clone().requires_grad_(True)
    F=ten(x['F'].reshape(1,1,-1,3)).requires_grad_(True)
    u=net(with_stiffness(data,k),F,k)[0].reshape(-1)[int(x['free'][m])]
    g,j=torch.autograd.grad(u,(k,F))
    gm=(k.detach()*g).detach().numpy().ravel();dual=j.detach().numpy().ravel()[x['free']]
    return u.item(),gm,gm+weight_part(x,dual)
def b11_weights():
    W={}
    for s in SEEDS:
        z=load(S/f'03/runs/B11_{s}.npz')
        W[s]=[z[f'w{i}'][199].copy() for i in range(9)]
    return W
def b11_prediction(x,W):
    sys.path.insert(0,str(S/'03'))
    import model03 as b
    F=x['F'];G=b.graph(x);L=b.features(x,F)
    return {s:b.prediction(x,G,F,w,features0=L) for s,w in W.items()}
def b11_grad(x,m,t,stored,W):
    # M is the published full derivative. G adds the exact derivative in the load channel,
    # using only sources within four graph hops for the local contribution.
    sys.path.insert(0,str(S/'03'));import model03 as b
    G=b.graph(x);n=len(x['xyz_m']);f=x['free'];src=f[m]//3
    dist=b.distance(x,[src]);active=np.flatnonzero((dist<=4)&np.isin(3*np.arange(n)+2,f))
    # Chunks avoid materializing a dense all-pairs local kernel.
    local=np.zeros((n,16))
    for j in range(0,len(active),16):
        ids=active[j:j+16]
        F=np.zeros((len(ids),n*3));F[np.arange(len(ids)),3*ids+2]=1.
        local[ids]=b.features(x,F)[0][:,m,:]
    ans={};f0=x['F'][0]
    for seed,w in W.items():
        scale=1+np.tanh(G['g']@w[1])
        # o.code: force columns XYZ grouped within each pool channel.
        vec=w[0]@(scale*(w[2]@G['U'][m]))
        j=(G['pool']@vec.reshape(-1,3)).ravel()
        gates=b.gate(w,G['g'])[0][0].prod(0)
        j[2::3]+=local@(w[6]*gates)
        jm=stored[t+'_'+str(seed)][0];gg=jm+weight_part(x,j[f])
        base=load(DEV/f'predictions/{t}/B11_{seed}_20000.npz')['u'][5,m]
        # The computed local channel above covers vertical loads only; cross-check the adjoint with a new vertical field.
        ans[seed]=(base,jm,gg)
    probe=np.zeros_like(x['F']);probe[0,2::3]=np.random.default_rng(497).normal(size=n)*1000
    allp=b11_prediction(dict(x,F=probe),W)
    for seed,w in W.items():
        vec=w[0]@((1+np.tanh(G['g']@w[1]))*(w[2]@G['U'][m]))
        j=(G['pool']@vec.reshape(-1,3)).ravel()
        j[2::3]+=local@(w[6]*b.gate(w,G['g'])[0][0].prod(0))
        assert np.isclose(probe[0,f]@j[f],allp[seed][0][0,m],rtol=1e-9,atol=1e-12)
    return ans
def csr(M):
    z=M.tocsr()
    return torch.sparse_csr_tensor(ind(z.indptr),ind(z.indices),ten(z.data),size=z.shape,dtype=torch.float64)
def torch_orth(X):
    Q,R=torch.linalg.qr(X,mode='reduced')
    return Q*torch.sign(torch.diag(R))
def phys_grad(x,m,models):
    # AD through all block inversions, geometric QR, projected moment updates, readout and stiffness.
    # No dense nf x nf kernel is constructed. Chunked checkpoints bound peak memory.
    bf,bc,k0,K=system(x);i0,j0=x['connectivity'].T;nf=len(x['free']);p=x['xyz_m'];f=ind(x['free'])
    beta=torch.zeros(len(k0),dtype=torch.float64,requires_grad=True)
    kv=ten(k0)*(1+beta);scale=kv.mean();k=kv/scale
    i,j=ind(i0),ind(j0)
    e=ten((p[j0]-p[i0])/x['length_m'][:,None]);unit=k[:,None,None]*e[:,:,None]*e[:,None,:]
    D=torch.zeros((len(p),3,3),dtype=k.dtype).index_add(0,i,unit).index_add(0,j,unit)
    mask=np.zeros(p.size);mask[x['free']]=1;mask=ten(mask.reshape(-1,3))
    D=torch.linalg.inv(D*mask[:,:,None]*mask[:,None,:]+torch.eye(3,dtype=k.dtype)*(1-mask[:,:,None]))
    B=csr(bf);BT=csr(bf.T)
    # The transpose of a sparse CSR is CSC; use a paired custom linear map to keep the backward pass sparse.
    class Apply(torch.autograd.Function):
        @staticmethod
        def forward(ctx,v,rev):
            ctx.rev=rev
            return torch.sparse.mm(BT if rev else B,v)
        @staticmethod
        def backward(ctx,g):
            return torch.sparse.mm(B if ctx.rev else BT,g),None
    def stiffness(V,k):return Apply.apply(k[:,None]*Apply.apply(V,False),True)
    def block(R,D):
        A=R.new_zeros((p.size,R.shape[1])).index_copy(0,f,R)
        return (D@A.reshape(len(p),3,-1)).reshape(A.shape).index_select(0,f)
    V0,T0=shapes(x);V=ten(V0);phi=ten(orth(T0));psi=ten(fields(x))
    for _ in range(4):V=V-(2/3)*block(stiffness(V,k),D)
    V=torch_orth(V)
    Y=block(phi,D);inv=torch.linalg.solve(phi.T@Y,Y.T).T
    past=state=torch.cat((V,torch.zeros_like(psi)),dim=1)
    force=torch.cat((torch.zeros_like(V),psi),dim=1)
    def group(now,old,k,D,inv):
        for _ in range(8):
            R=block(stiffness(now,k)-force,D)
            R=R-inv@(phi.T@R)
            new=now-OMEGA*R+MOM*(now-old)
            old,now=now,new
        return now,old
    assert DEPTH%8==0
    for _ in range(DEPTH//8):
        state,past=checkpoint(group,state,past,k,D,inv,use_reentrant=False,preserve_rng_state=False)
    en=torch.sqrt((state*stiffness(state,k)).sum(0).clamp_min(1e-18))
    Z=state[:,54:]/en[54:]
    feats,msg=local_descriptor(x);msg=ten(msg)*k[:,None]
    agg=torch.zeros((len(p),msg.shape[1]),dtype=k.dtype).index_add(0,i,msg).index_add(0,j,msg)
    des=torch.cat((ten(feats),agg/8,ten(np.ones((len(p),1)))),dim=1)
    FF=ten(x['F'][0,x['free']]).requires_grad_(True)
    def single(q):
        Q=torch_orth(q);H=Q.T@stiffness(Q,k)
        return Q[m]@torch.linalg.solve(H,Q.T@FF)/scale
    outputs={('V4',0):single(V),('V64',0):single(state[:,:54])}
    for s,net in models.items():
        a,W=net(des[None],en[None,:54])
        Z0=V+a*(state[:,:54]-V)+Z@W[0]
        outputs['Learned',s]=single(Z0)
    ans={}
    for j,(key,y) in enumerate(outputs.items()):
        g,w=torch.autograd.grad(y,(beta,FF),retain_graph=j<len(outputs)-1)
        g=g.detach().numpy()
        ans[key]=(y.item(),g,g+weight_part(x,w.detach().numpy()))
    return ans
