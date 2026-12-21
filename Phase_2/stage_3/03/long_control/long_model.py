"""One B11 + coarse graph branch. No labels, fitted statistics or FE solves in this path."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine03 import *
from fit03 import guard
P=Path('long_control')
name='B11L'
winds=keys[2:6]
extra=8
side=5
taps=(2,8)
def flat(w):return digest(np.concatenate([m.ravel() for m in w]))
def coarse_map(x):
    # Bilinear partitions in structural plan coordinates. Both chord layers contribute.
    xy=x['xyz_m'][:,:2]
    length=np.ptp(xy,axis=0)
    assert min(length)>0
    uv=(xy-xy.min(0))/length*(side-1)
    ix=np.stack(np.unravel_index(np.arange(side**2),(side,side)),axis=1)
    interp=np.maximum(1-abs(uv[:,None,:]-ix[None,:,:]),0).prod(2)
    mass=interp.sum(0)
    assert np.all(mass>0) and abs(interp.sum(1)-1).max()<1e-12
    diff=abs(ix[:,None,:]-ix[None,:,:])
    edges=(diff.sum(2)==1)
    A=edges*(diff@((side-1)/length)**2)
    lap=np.diag(A.sum(1))-A
    T=np.eye(side**2)-.8*lap/lap.diagonal().max()
    assert T.min()>=0 and abs(T.sum(1)-1).max()<1e-12 and np.linalg.matrix_power(T,8).min()>0
    return interp,mass,T

def coarse(x,F):
    p,mass,T=coarse_map(x)
    n=len(p);batch=len(F)
    f=np.zeros_like(F);f[:,x['free']]=F[:,x['free']]
    h=(p.T@f.reshape(batch,n,3))/mass[None,:,None]
    ij=x['connectivity'];i,j=ij.T
    e=(x['xyz_m'][j]-x['xyz_m'][i])/x['length_m'][:,None]
    k=x['E_Pa']*x['area_m2']/x['length_m']
    top=np.unique(ij[x['member_role']=='upper_chord'])
    sign=-np.ones(n);sign[top]=1.
    support=np.unique(x['fixed']//3)
    d=distance(x,support);assert np.isfinite(d).all() and d.max()>0
    envelope=.25+d/d.max()
    out=[[],[],[]]
    for it in range(1,max(taps)+1):
        h=T@h
        if it not in taps:continue
        v=p@h
        # Planar and vertical fields, a layer-odd bending slope, and a support-distance field.
        gx,gy=np.gradient(h[:,:,2].reshape(batch,side,side),axis=(1,2))
        dz=np.stack([gx,gy,np.zeros_like(gx)],axis=-1).reshape(batch,side**2,3)
        slope=(p@dz)*sign[None,:,None]
        for u in (v*[1,1,0],v*[0,0,1],slope,v*envelope[None,:,None]):
            flat_u=u.reshape(batch,-1)
            out[0].append(flat_u[:,x['free']]*(4*np.sqrt(n)/k.mean()))
            out[1].append(np.einsum('bmk,mk->bm',u[:,j]-u[:,i],e)*np.sqrt(n)*k/k.mean())
            out[2].append(-flat_u[:,x['fixed']]*(n/len(support)))
    return [np.stack(v,axis=2) for v in out]

def combined(x,F):
    return [np.concatenate((a,b),axis=2) for a,b in zip(features(x,F),coarse(x,F))]
def long_init(seed,G):
    base=init(seed,G,True)
    rng=np.random.default_rng(np.random.SeedSequence([3104,341,seed]))
    g=rng.normal(0,.08,(len(G['g']),H,extra))
    head=[rng.normal(0,.002,extra) for _ in Q]
    gates=np.concatenate([base[5].reshape(len(G['g']),H,K),g],axis=2).reshape(len(G['g']),-1)
    w=base[:5]+[gates]+[np.r_[a,b] for a,b in zip(base[6:],head)]
    assert all(np.array_equal(a,b) for a,b in zip(base,without(w)))
    return w,dict(init_global=flat(base[:5]),init_local=flat(base[5:]),init_coarse=flat([g]+head))
def without(w):
    return w[:5]+[w[5].reshape(len(w[5]),H,K+extra)[:,:,:K].reshape(len(w[5]),-1)]+[a[:K] for a in w[6:]]
def gate(W,g):
    t=np.tanh((g@W[5]).reshape(-1,H,K+extra))
    return 1+.5*t,t
def predict_long(x,G,F,W,L=None):
    if L is None:L=combined(x,F)
    base=prediction(x,G,F,without(W),features0=[z[:,:,:K] for z in L])
    coeff=gate(W,G['g'])[0][0,:,K:].prod(0)
    # base already includes the constraint subtraction, so no second -Fc.
    return [b+v[:,:,K:]@(coeff*w[K:]) for b,v,w in zip(base,L,W[6:])]

# Original engine03 loss, Adam and validation. The extended gate above uses 24 columns.
def loss(W,data,I,grad=True,validation=False):
    # I indexes a healthy (parent, load) pair. No old seven-state ID mapping.
    P=I//(34 if validation else 50)
    z=data['z'][I];g=data['g'][P]
    h,y,t=o.encode(W,z,g)
    local=len(W)>5
    if local:
        layers,tanh=gate(W,g)
        gains=layers.prod(1);dgain=np.zeros_like(gains);dw=[]
    if grad:dh=0;gradients=[]
    errors=[];objective=0.
    for j,q in enumerate('UNT'):
        w=W[2+j];a=h@w
        M=data[q+'m'];b=data[q+'b'][I];d=data[q+'d'][I]
        if validation:
            v=(a.reshape(len(M),34,-1)@M).reshape(a.shape)
        else:v=np.einsum('bij,bj->bi',M[P],a)
        sq=((v-2*b)*a).sum(1)+data[q+'c'][I]
        if local:
            u=gains*W[6+j];l=data[q+'y'][I];cross=data[q+'x'][I]
            lv=np.einsum('bij,bj->bi',data[q+'l'][I],u)
            c=np.einsum('bij,bj->bi',cross,a)
            sq+=((lv+2*(c-l))*u).sum(1)
        e=sq*d
        objective+=e.mean()/3
        if not grad:errors.append(e);continue
        if local:
            v+=np.einsum('bij,bi->bj',cross,u)
            da=(lv+c-l)*(2*d[:,None])/(3*len(I))
            dgain+=da*W[6+j];dw.append((da*gains).sum(0))
        dx=(v-b)*(2*d[:,None])/(3*len(I))
        dh+=dx@w.T;gradients.append(h.T@dx)
    if not grad:
        errors=np.array(errors).T
        assert np.isfinite(errors).all() and errors.min()>-1e-8
        return np.sqrt(np.maximum(errors,0))
    grads=[z.T@(dh*(1+t)),g.T@(dh*y*(1-t*t))]+gradients
    if local:
        gradgate=(dgain*gains)[:,None,:]/layers*.5*(1-tanh*tanh)
        grads+=[g.T@gradgate.reshape(len(I),-1)]+dw
    return objective,grads

def step(opt,Z,I,micro=16):
    if micro==16:
        val,grad=loss(opt.W,Z,I)
    else:
        assert len(I)%micro==0
        val=0.;grad=[np.zeros_like(w) for w in opt.W]
        for a in range(0,len(I),micro):
            l,g=loss(opt.W,Z,I[a:a+micro]);val+=l*micro/len(I)
            for v,d in zip(grad,g):v+=d*micro/len(I)
    opt.i+=1
    a=.001/(1-.9**opt.i);b=1/np.sqrt(1-.999**opt.i)
    for w,m,v,d in zip(opt.W,opt.m,opt.v,grad):
        m*=.9;m+=.1*d;v*=.999;v+=.001*d*d
        w-=a*m/(np.sqrt(v)*b+1e-8)
    assert np.isfinite(val) and val>=-1e-9
    return val

def validate(W,Z):
    v=loss(W,Z,np.arange(34*18),False,True).reshape(18,34,3)
    assert v.shape==(18,34,3)
    t=v[:,:30].mean();p=v[:,30:].mean()
    return dict(template=t,primary=p,selection=.5*(t+p),valid=612)
