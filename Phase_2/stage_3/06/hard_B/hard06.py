"""06.1B only. FP64 displacement-only B11-S, three-channel loss, lambda=0."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B.parent))
from base06 import b,np,norm,sha,ROOT,ST,A,D,read,js,table,dump,save,seeds,Q,floors,inner,templates,heads,freeze
from operators06 import mechanics

WIDS=(0,1,2,5,6)
def start(seed):
    assert seed in seeds
    full=b.init(seed,b.graph(b.train.inputs(b.tr[0])),True)
    receipt=js(A/f'runs/B11_{seed}.json')
    for key,part in [('init_global',full[:5]),('init_local',full[5:])]:
        assert receipt[key]==b.digest(np.concatenate([a.ravel() for a in part]))
    return [full[j].copy() for j in WIDS]

def order(seed):
    f=A/f'orders/{seed}.npz'
    assert sha(f)==js(A/f'runs/B11_{seed}.json')['order_sha']
    a=b.load(f)
    I=a['Hplus_index']
    assert I.shape==(20000,16) and np.array_equal(I,50*a['parent']+a['slot'])
    assert np.array_equal(I//50,a['H_index']//50)
    for seg in np.split(I,2):
        for i in range(0,seg.size,6500):
            part=seg.ravel()[i:i+6500]
            assert len(np.unique(part))==len(part)
    return I

def coeff(W,z,g):
    h,y,t=b.o.encode(W,z,g)
    th=np.tanh(g@W[3]).reshape(-1,4,16)
    gates=1+.5*th
    gain=gates.prod(1)
    return np.concatenate([h@W[2],gain*W[4]],axis=1),(h,y,t,th,gates,gain)

def predict(x,G,F,W,L=None):
    """Only geometry, complete forces and learned weights. No training statistics."""
    if L is None:L=b.features(x,F)[0]
    ab,_=coeff(W,b.o.code(G,F),np.broadcast_to(G['g'],(len(F),len(G['g']))))
    u=ab[:,:54]@G['U'].T+np.einsum('ijk,ik->ij',L,ab[:,54:])
    k=x['E_Pa']*x['area_m2']/x['length_m']
    return b.o.recover(x,k,F,u)

def stats(x,F,Y):
    # Y has only unshifted targets. R+Fc appears in numerator, R alone in denominator.
    G=b.graph(x)
    kg,An,Kcf,Kff=mechanics(x)
    assert np.allclose(kg,x['area_m2']*x['E_Pa']/x['length_m'],atol=0,rtol=1e-13)
    f,c=x['free'],x['fixed']
    V,L=G['U'],b.features(x,F)[0]
    n=len(F)
    assert V.shape==(len(f),54) and L.shape==(n,len(f),16)
    def apply(M):
        return (M@L.transpose(1,0,2).reshape(len(f),-1)).reshape(-1,n,16).transpose(1,0,2)
    gram=np.empty((n,3,70,70))
    rhs=np.empty((n,3,70))
    const=np.empty((n,3))
    for j,q in enumerate(Q):
        y=Y[q]
        target=y+F[:,c] if q=='R' else y
        d=1/np.maximum(np.sum(y*y,axis=1),floors[j]**2)
        M=[None,An,Kcf][j]
        v,l=(V,L) if j==0 else (M@V,apply(M))
        vt=l.transpose(0,2,1)
        gg=gram[:,j]
        gg[:,:54,:54]=v.T@v
        gg[:,54:,:54]=vt@v
        gg[:,:54,54:]=gg[:,54:,:54].transpose(0,2,1)
        gg[:,54:,54:]=vt@l
        gg*=d[:,None,None]
        rhs[:,j,:54]=(target@v)*d[:,None]
        rhs[:,j,54:]=np.einsum('ijk,ij->ik',l,target)*d[:,None]
        const[:,j]=np.sum(target**2,axis=1)*d
    def maxrel(a,t,floor):
        return float(np.max(norm(a-t,axis=1)/np.maximum(norm(t,axis=1),floor)))
    truth=dict(FE_N=maxrel((An@Y['u'].T).T,Y['N'],1.e-6),
               FE_R=maxrel((Kcf@Y['u'].T).T-F[:,c],Y['R'],1.),
               FE_free=maxrel((Kff@Y['u'].T).T,F[:,f],1.e-12))
    assert max(truth.values())<=1.e-10,truth
    return dict(g=np.repeat(G['g'][None],n,axis=0),z=b.o.code(G,F),M=gram,r=rhs,c=const),truth

def averaged(Z):
    return {k:(v.mean(1) if k in ('M','r','c') else v) for k,v in Z.items()}

def loss(W,Z,I):
    z,g=Z['z'][I],Z['g'][I]
    a,(h,y,t,th,gates,gain)=coeff(W,z,g)
    Ma=np.einsum('bij,bj->bi',Z['M'][I],a)
    r=Z['r'][I]
    val=np.mean(((Ma-2*r)*a).sum(1)+Z['c'][I])
    da=(Ma-r)*(2/len(I))
    dh=da[:,:54]@W[2].T
    gate_adj=(da[:,54:]*W[4]*gain)[:,None,:]/gates*.5*(1-th*th)
    grads=[z.T@(dh*(1+t)),g.T@(dh*y*(1-t*t)),h.T@da[:,:54],
           g.T@gate_adj.reshape(len(I),-1),(da[:,54:]*gain).sum(0)]
    assert np.isfinite(val) and val>=-1e-9
    return val,grads

def errors(W,Z):
    a,_=coeff(W,Z['z'],Z['g'])
    sq=np.einsum('bqi,bi->bq',np.einsum('bqij,bj->bqi',Z['M'],a)-2*Z['r'],a)+Z['c']
    assert np.isfinite(sq).all() and sq.min()>-1e-9
    return np.sqrt(np.maximum(sq,0))

def fetch(t):
    view=b.train if t in b.tr else b.select
    keys=b.keys if t in b.tr else templates+inner
    assert list(view.keys(t))==keys
    x=view.inputs(t,keys)
    F=x.pop('F')
    return x,F,view.targets(t,keys)

def cache_path(t):
    return B/'stats'/f'{t}.npz'

def assemble(tags):
    # Allocate once. Full three-channel quadratics are kept only for validation.
    result={}
    for j,t in enumerate(tags):
        part=b.load(cache_path(t))
        for k,a in part.items():
            n=len(a)
            if not j:result[k]=np.empty((len(tags)*n,*a.shape[1:]),dtype=np.float64)
            result[k][j*n:(j+1)*n]=a
    return result

