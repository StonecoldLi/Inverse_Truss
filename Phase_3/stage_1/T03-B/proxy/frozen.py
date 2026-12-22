"""Compute historical static Z candidate curves in batches. No data readers."""
from types import SimpleNamespace
import ast
from time import perf_counter
import numpy as np
from numpy.linalg import norm
import scipy.sparse as sp
RATES=np.r_[np.arange(1,9)/10,.05+1e-4,.05-1e-4,.05+5e-5,.05-5e-5]
def compiled(src, names, **extra):
    module=ast.parse(src.read_bytes(),filename=str(src));names=names.split()
    module.body=[v for v in module.body if isinstance(v,ast.FunctionDef) and v.name in names]
    assert sorted(v.name for v in module.body)==sorted(names)
    ns=dict(np=np,sp=sp,norm=norm,**extra)
    exec(compile(module,str(src),'exec'),ns)
    return SimpleNamespace(**{k:ns[k] for k in names})
def reference(x,F,W0,W1,o,model):
    pick=x['pick'];sl=np.searchsorted(x['free'],3*pick+2);assert np.array_equal(x['free'][sl],3*pick+2)
    k=x['E_Pa']*x['area_m2']/x['length_m']
    def fun(i,d,altexplicit=False):
        ks=k.copy();ks[i]*=1-d
        g=o.graph(x,ks,heads=False)
        u=o.encode(W0,o.code(g,F),g['g'])[0]@W0[2]@g['U'][sl].T
        key='E_Pa' if altexplicit else 'area_m2'
        v=x[key].copy();v[i]*=1-d
        y=dict(x,**{key:v})
        b=model.prediction(y,model.graph(y),F,W1,explicit=altexplicit)[0][:,sl]
        return np.stack([u.T,b.T])*1000
    return fun

def global_maps(x,F,W0,W1,o):
    """Use unchanged reference graph basis, update d_i-dependent moments/strength or mean EA."""
    L=x['length_m'];EA=x['E_Pa']*x['area_m2'];k=EA/L;pick=x['pick']
    g=o.graph(x,k,heads=False);cd=o.code(g,F);sl=np.searchsorted(x['free'],pick*3+2)
    A=g['U'][sl];p=x['xyz_m'];m=len(k);n=len(p);P=2000*n
    a,b=g['pool'][:,1:3].T*P;i,j=x['connectivity'].T
    da=(a[i]+a[j])/2;db=(b[i]+b[j])/2
    e=(p[j]-p[i])/norm(p[j]-p[i],axis=1)[:,None]
    moments=np.column_stack((da,db,da*db,e[:,2]**2))
    att=g['pool'][:,6:10]*P;deg=np.bincount(np.r_[i,j],minlength=n)
    ff=np.zeros_like(F);ff[:,x['free']]=F[:,x['free']]
    ff=ff.reshape(2,n,3)
    dc=-((att[j]/deg[i,None])[:,None,:,None]*ff[:,i].transpose(1,0,2)[:,:,None,:]+
         (att[i]/deg[j,None])[:,None,:,None]*ff[:,j].transpose(1,0,2)[:,:,None,:]).reshape(m,2,12)/P
    anchors=((pick[None]==i[:,None])|(pick[None]==j[:,None])).astype(float)
    d=RATES[:,None];ratio=1-d*(EA/EA.sum())
    gates=1+.5*np.tanh((g['g']@W1[5])[None,None,:]+(ratio-1)[:,:,None]*(EA.mean()/6e8)*W1[5][8])
    gates=gates.reshape(len(d),m,4,16).prod(2)*W1[6]
    y0=np.empty((len(d),m,len(pick),2));y1=np.empty_like(y0)
    ticks={}
    for name,w,data in [('D0',W0,y0),('B11',W1,y1)]:
        start=perf_counter();h0=cd@w[0];gate=g['g']@w[1]
        out=w[2]@A.T
        b=((h0*(1+np.tanh(gate)))@out).T
        if name=='D0':
            hinc=dc@w[0][-12:];dg=.02*moments@w[1][-4:]
        for j,r in enumerate(RATES):
            if name=='D0':
                h=(h0+r*hinc)*(1+np.tanh(gate+r*dg))[:,None,:]
                data[j]=(h@out).transpose(0,2,1)*(1+.025*r*anchors)[:,:,None]-b
            else:
                h=h0*(1+np.tanh(gate+(ratio[j]-1)[:,None]*(EA.mean()/6e8)*w[1][8]))[:,None,:]
                data[j]=(h@out).transpose(0,2,1)/ratio[j,:,None,None]-b
        ticks[name+'_global_s']=perf_counter()-start
    return y0,y1,gates,ticks

def block_values(M,end):
    return np.asarray(M[np.repeat(end,8,axis=1).ravel(),np.tile(end,(1,8)).ravel()]).reshape(len(end),8,8)
def evalpoly(coeff,x):
    v=coeff[-1]
    for q in reversed(coeff[:-1]):v=q+v*x
    return v
def accumulate(out, end, orig, diag, E, alpha, beta, X, Z, side):
    """4 layers on an edge-modified graph: A = S + alpha E, full layer A + beta E_i.
    out[m,p,r,2] receives the local correction. E_i acts only on the two endpoints.
    Prefixes: (A+beta E_i)^j X = A^j X + sum(A^(j-1-t) beta E_i prefix_t).
    Compute only entries touched in the first 3 hops and measured in the fourth.
    """
    m=len(end);n=len(diag);r=alpha.shape[1];indices=end.ravel()
    blockE=block_values(E,end);blockEE=block_values((E@E).tocsr(),end)
    ds=diag[end]
    f=alpha[:,None,:,None];b=beta[:,None,:,None]
    poly=[X];src=[]
    for t in range(4):
        v=evalpoly([q[end][:,:,None,:] for q in poly],f)
        if t>=1:v=v+src[-1]
        if t>=2:v+=ds[:,:,None,None]*src[-2]+f*((blockE@src[-2].reshape(m,8,-1)).reshape(m,8,r,2))
        if t>=3:
            s=src[-3].reshape(m,8,-1)
            v+=((ds**2)[:,:,None]*s).reshape(m,8,r,2)
            v+=f*((blockE@(ds[:,:,None]*s)+ds[:,:,None]*(blockE@s)).reshape(m,8,r,2))
            v+=f**2*((blockEE@s).reshape(m,8,r,2))
        src.append((orig@v.reshape(m,8,-1)).reshape(m,8,-1,2)*b)
        poly=nextpoly(poly,E,diag)
    # Base powers projected at Z nodes.
    V=sp.eye(n,format='csr')[Z];power=[V]
    for j in range(4):
        source=src[3-j].reshape(m,8,2*r)
        for k,Q in enumerate(power):
            q=Q[:,indices].tocoo()
            if not len(q.data):continue
            active,inv=np.unique(q.row*m+q.col//8,return_inverse=True)
            # Gather only active (measurement, member) pairs.
            im,ip=active%m,active//m
            A=sp.csr_matrix((q.data,(inv,q.col)),shape=(len(im),8*m))
            contrib=(A@source.reshape(8*m,2*r)).reshape(len(im),r,2)
            out[im,ip]+=contrib*(side[im]*alpha[im]**k)[:,:,None]
        if j!=3:power=nextpoly(power,E,diag,reverse=True)
    return np.stack([q[Z] for q in poly],axis=0)

def nextpoly(v,E,S,reverse=False):
    a=[q.multiply(S).tocsr() if reverse else S[:,None]*q for q in v]
    b=[q@E if reverse else E@q for q in v]
    return [a[0]]+[u+w for u,w in zip(a[1:],b[:-1])]+[b[-1]]

def local_map(x,F,W,gates,o):
    """Historical B11 local branch. Check single-rod predictions with original model03."""
    p=x['xyz_m'];n=len(p);i,j=x['connectivity'].T;m=len(i);r=len(RATES)
    l=x['length_m'];e=(p[j]-p[i])/l[:,None];k=x['E_Pa']*x['area_m2']/l
    scale=k.mean();ratio=k/scale;pick=x['pick'];zslot=pick*4+2
    mask=np.zeros(3*n);mask[x['fixed']]=1;support=mask.reshape(n,3)
    pos=2*(p-p.min(0))/np.maximum(np.ptp(p,axis=0),1e-9)-1;a,b,z=pos.T
    top=np.zeros(n);top[np.unique(x['connectivity'][x['member_role']=='upper_chord'])]=1
    X=np.zeros_like(F);X[:,x['free']]=F[:,x['free']];X=X.reshape(2,n,3)
    deg=np.bincount(np.r_[i,j],minlength=n);dg=np.sqrt(deg[i]*deg[j])
    eye=np.eye(3);ee=e[:,:,None]*e[:,None,:]
    base=np.zeros((len(pick),2))
    out=np.zeros((m,len(pick),r,2))
    endpoints=np.column_stack([4*i[:,None]+np.arange(4),4*j[:,None]+np.arange(4)])
    ix,jx=4*np.r_[j,i][:,None]+np.arange(4),4*np.r_[i,j][:,None]+np.arange(4)
    keys=(np.repeat(ix,4,axis=1).ravel(),np.tile(jx,(1,4)).ravel())
    refg=o.graph(x,k,heads=False)['g'];old_gate=(1+.5*np.tanh((refg@W[5]).reshape(4,16))).prod(0)*W[6]
    inv_scale=1/(1-RATES[None,:]*(k/k.sum())[:,None])
    # For each bank the unchanged propagator contributes A^j X, degree j in alpha.
    # Gather its projection for a single GEMM at the end.
    coeff=[];design=[]
    for c in range(16):
        mode=c%4;g=c//4;ex=(0,.5,1,-.5)[g]
        s=(1.,.6,-.35,.25)[mode]
        axis=np.array([[0,0,1],[1,0,0],[0,1,0],[0,0,1.]])[g]
        factor=1+(.0,.25,-.25,.35)[mode]*z+.12*(a*a+b*b-1)*g/3+.15*(top-.5)*g
        h=np.empty((n,4,2));h[:,:3,:]=(X*factor[None,:,None]).transpose(1,2,0)
        h[:,3,:]=(X@axis).T*factor[:,None];h=h.reshape(-1,2)
        w=ratio**ex/dg
        block=np.empty((m,4,4));block[:,:3,:3]=((1.,.2,.45,-.1)[mode]*eye+(0.,1.7,-1.2,2.)[mode]*ee)
        block[:,3,3]=(.65,.85,-.6,.55)[mode];block[:,3,:3]=e*(.1+.15*g)
        block[:,:3,3]=e*(.15+.14*mode);block*=w[:,None,None]
        rev=block.copy();rev[:,3,:3]*=-1;rev[:,:3,3]*=-1
        diagonal=np.ones((n,4))*s;diagonal[:,:3]*=(1-.4*support);diagonal[:,3]+=.08*z
        diag=diagonal.ravel()*.68
        E=sp.coo_matrix((np.concatenate([block,rev]).ravel()*.68,keys),shape=(4*n,4*n)).tocsr()
        E.eliminate_zeros()
        alpha=inv_scale**ex;beta=alpha*((1-RATES[None,:])**ex-1)
        side=gates[:,:,c].T*inv_scale
        if ex==0:
            for _ in range(4):h=E@h+diag[:,None]*h
            y=h[zslot][None];design.append(side.reshape(m*r,1))
        else:
            orig=np.zeros((m,8,8));orig[:,:4,4:]=rev*.68;orig[:,4:,:4]=block*.68
            y=accumulate(out,endpoints,orig,diag,E,alpha,beta,h,zslot,side)
            design.append(np.stack([side*alpha**d for d in range(5)],axis=2).reshape(m*r,5))
        coeff.append(y.reshape(len(y),-1));base+=y.sum(axis=0)*old_gate[c]
    u=(np.concatenate(design,1)@np.concatenate(coeff,0)).reshape(m,r,len(pick),2).transpose(0,2,1,3)
    out+=u;out-=base[None,:,None,:];out*=(1+.25*z[pick])[None,:,None,None]*(4/scale)
    return out.transpose(2,0,1,3)

def libraries(x,o,model,W0,W1,legacy=None):
    """Return interpolating grids and derivatives. Only nominal features, no observation inputs."""
    start=perf_counter();x['H__A']=x['area_m2'];x['H__E']=x['E_Pa']
    F=np.ascontiguousarray(x['force'].reshape(2,-1),dtype=np.float64);m=len(x['member_ids'])
    cache0,cache1,gates,ticks=global_maps(x,F,W0,W1,o)
    t=perf_counter();cache1+=local_map(x,F,W1,gates,o);ticks['B11_local_s']=perf_counter()-t
    ticks['batched_setup_total_s']=perf_counter()-start
    fn=reference(x,F,W0,W1,o,model)
    healthy=fn(0,0)
    all_data=[cache0*1000,cache1*1000]; checks=[];ans={}
    for role in ('upper_chord','lower_chord','web'):
        i=np.flatnonzero(x['member_role']==role)[0]
        for j in (1,7,10,11):
            d=RATES[j]
            y=fn(i,d)
            candidate=np.stack([a[j,i] for a in all_data])
            field_err=abs(y-healthy-candidate).max(axis=(1,2))
            compare=fn(i,d,True)
            scope_err=np.max(abs(compare-y))
            assert max(*field_err,scope_err)<=1.e-8,(role,i,d,field_err,scope_err)
            checks.append(dict(member=x['member_ids'][i],role=role,d=d,D0_mm=field_err[0],B11_mm=field_err[1],explicit_equal_EA_mm=scope_err))
    for name,batch in zip(('D0','B11'),all_data):
        delta=np.concatenate([np.zeros_like(batch[0:1]),batch[:8]])
        grad=(batch[10]-batch[11])/1.e-4
        err=norm(grad-(batch[8]-batch[9])/2.e-4,axis=1)
        limit=1.e-7+1.e-5*norm(grad,axis=1)
        assert np.all(err<=limit),(name,err.max(),np.max(err/limit))
        ticks[name+'_fd_n']=err.size;ticks[name+'_fd_max']=err.max();ticks[name+'_fd_ratio']=np.max(err/limit)
        if legacy:
            z=legacy[name];pick=x['pick']
            assert all(np.array_equal(z[q],x[q]) for q in ('node_ids','member_ids'))
            gap=abs(delta-z['delta'][:,:,pick,:]).max()
            drift=norm(grad-z['grad'][:,pick,:],axis=1)
            ticks[name+'_legacy_grid_mm']=gap;ticks[name+'_legacy_deriv_max']=drift.max()
            assert gap<=1e-8 and np.all(drift<=limit),(name,gap,drift.max())
        ans[name]=(delta,grad)
    ticks['control_s']=perf_counter()-start-ticks['batched_setup_total_s']
    return ans,ticks,checks
