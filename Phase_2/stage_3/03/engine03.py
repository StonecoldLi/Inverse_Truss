"""Exact block quadratics of the supervised loss. Inputs to inference never use these statistics."""
from model03 import *
def stats(x,F,Y,local=True):
    G=graph(x)
    groups=[slice(0,38),slice(38,None)] if len(F)==50 else [slice(None)]
    X=dict(g=G['g'][None],z=np.vstack([o.code(G,F[r]) for r in groups]))
    if local:L=features(x,F)
    for j,q in enumerate('UNT'):
        y=Y[Q[j]]
        b=y+F[:,x['fixed']] if j==2 else y
        a=G[q];X[q+'m']=(a.T@a)[None]
        X[q+'b']=np.vstack([b[r]@a for r in groups])
        X[q+'c']=(b*b).sum(1);X[q+'d']=1/np.maximum(o.FLOOR[j]**2,(y**2).sum(1))
        if local:
            v=L[j].transpose(0,2,1)
            X[q+'x']=v@a;X[q+'l']=v@L[j]
            X[q+'y']=np.einsum('bki,bi->bk',v,b)
    return X

def prepare(tags):
    # Only approved training and selection views. Per-slot force and stiffness receipts.
    roster={(r['tag'],r['key']):r for r in rows(S/'02/loads.csv')}
    oldtags=read(OLD/'cache/tags.json')
    saved={k:np.load(OLD/'cache'/(k+'.npy'),mmap_mode='r') for k in ['g','z']+[q+c for q in 'UNT' for c in 'mbcd']}
    for t in tags:
        path=Path('stats')/(t+'.npz')
        if (R/path).exists() and (R/'slots'/(t+'.csv')).exists():continue
        v=train if t in tr else select
        start=now()
        x=v.inputs(t);Y=v.targets(t);F=x['F'];ids=v.keys(t)
        assert list(ids)==(keys if t in tr else templates+inner)
        k=x['E_Pa']*x['area_m2']/x['length_m'];kh=digest(k)
        receipts=[]
        for h,b in enumerate(ids):
            r=roster[t,b]
            assert r['state']=='H' and r['sha256']==digest(F[h]) and min(k)>0
            receipts.append(dict(**meta(t),parent=r['parent'],slot=h,key=b,state='H',force_sha=r['sha256'],stiffness_sha=kh,
                                 n_free=len(x['free']),bars=len(k),view=v.mode))
        Z=stats(x,F,Y)
        if t in tr:
            i=oldtags.index(t)
            for name,m in saved.items():
                if name=='g' or name.endswith('m'):a=m[i*7];b=Z[name][0]
                else:a=m[50*i:50*i+38];b=Z[name][:38]
                check(b,a,(t,name),1e-12)
                # For exact legacy replay use the verified historical rounding of shared entries.
                b[:]=a
        pack(path,**Z)
        table(Path('slots')/(t+'.csv'),receipts)
        print(t,round(now()-start,3),flush=True) if t in sample or t in tr[:2] else None
def assemble(tags):
    parts=defaultdict(list)
    for t in tags:
        for k,v in load(Path('stats')/(t+'.npz')).items():parts[k].append(v)
    return {k:np.concatenate(v) for k,v in parts.items()}

def order(n,seed,steps,tags):
    p=read(OLD/'plan.json')
    path=f'orders/{n}_{seed}.npy'
    assert sha(OLD/path)==p['orders'][path]
    a=np.load(OLD/path)
    assert np.array_equal(a,legacy.order(seed,p['views'][str(n)],10000))
    if steps>10000:
        tail=legacy.order(np.random.SeedSequence([3103,seed,10001]),p['views'][str(n)],10000)
        a=np.concatenate([a,tail],axis=1)
        with np.load(S/f'01/continuation/{seed}.npz') as z:assert np.array_equal(z['orders'],a[0])
    a=a[:,:steps]
    ref=read(OLD/'cache/tags.json')
    assert set(tags)=={ref[i] for i in p['views'][str(n)]}
    remap=np.array([tags.index(t) if t in tags else -1 for t in ref])
    I=remap[a//50]*50+a%50
    assert I.min()>=0 and np.array_equal(I[0]//50,I[1]//50)
    mask=(I[1]%50)<38
    assert np.array_equal(I[0][mask],I[1][mask]) and (I[0]%50<38).all()
    assert len(np.unique(I[0]))==n*38 and len(np.unique(I[1]))==n*50
    return I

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
def pack_weights(path,history,opt):
    pack(path,step=opt.i,**{f'w{i}':np.stack(arr) for i,arr in enumerate(zip(*history))},
         **{f'm{i}':a for i,a in enumerate(opt.m)},**{f'v{i}':a for i,a in enumerate(opt.v)})
if __name__=='__main__':
    assert read('bounds_gate.json')['applicable']
    prepare(tr[:25]+sel)
    print('prepared pilot')

