"""Per-example interpolation, equal-cardinality screening, one-step derivative substitution."""
from time import perf_counter
import numpy as np
from numpy.linalg import norm
def ms(t):return 1.e3*(perf_counter()-t)
def tau(d):return 1e-7+1e-10*d
def project(t,rho,z):
    ss=np.einsum('ij,ij->i',t,t)
    hi=.8/(1-.8*rho)
    c=np.divide(t@z,ss,where=ss*hi**2>1e-14,out=np.zeros_like(hi)).clip(0,hi)
    d=(c/(1+rho*c)).clip(0,.8)
    return norm(z-t*c[:,None],axis=1),d
def curve(delta):
    a=delta[:-1];v=np.diff(delta,axis=0)
    ss=np.einsum('ijk,ijk->ij',v,v)
    return a,v,np.einsum('ijk,ijk->ij',a,a),np.einsum('ijk,ijk->ij',a,v),ss
def piece(cur,z):
    a,v,aa,av,vv=cur
    az=a@z
    dot=(v@z)-av
    u=np.divide(dot,vv,where=vv>1e-24,out=np.zeros_like(dot)).clip(0,1)
    sq=aa-2*az+u*(u*vv-2*dot)
    ix=(np.argmin(sq,axis=0),np.arange(len(sq[0])))
    # Evaluate the winning residual with full vectors to avoid cancellation.
    b=norm(z-a[ix]-u[ix][:,None]*v[ix],axis=1)
    return b,((ix[0]+u[ix])*.1).clip(0,.8)
def literal(cur,z):
    a,v,aa,av,vv=cur
    best=np.full(len(aa[0]),np.inf)
    for j in range(8):
        e=z-a[j];dot=np.einsum('ij,ij->i',v[j],e)
        u=np.divide(dot,vv[j],where=vv[j]>1e-24,out=np.zeros_like(dot)).clip(0,1)
        best=np.minimum(best,norm(e-v[j]*u[:,None],axis=1))
    return best
def step(t,rho,z,grad):
    e=z-t*(.05/(1-.05*rho))[:,None]
    dot=np.einsum('ij,ij->i',grad,e);ss=np.einsum('ij,ij->i',grad,grad)
    raw=.05+np.divide(dot,ss,where=ss>1e-20,out=np.zeros_like(dot))
    d=raw.clip(0,.8)
    return norm(z-t*(d/(1-rho*d))[:,None],axis=1),d,raw
def groups(b,d,limit=10):
    ix=np.argsort(b);s=b[ix];t=tau(d);ends=[0]
    while ends[-1]<min(len(ix),limit):ends.append(int(np.searchsorted(s,s[ends[-1]]+t,side='right')))
    return ix,ends
def result(ctx,name,residual,height,indices,y,st,other_ms=0.,raw=None,screen=False):
    m=ctx['members'];assert np.isfinite(residual).all() and np.isfinite(height).all()
    ix,ends=groups(residual,y);cap=max(k for k in ends if k<=3)
    n=ends[1] if len(ends)>1 else 0
    best=residual[ix[0]] if n else y
    top=indices[ix[:cap]];d=height[ix[:cap]]
    assert np.all((d>=0.)&(d<=.8)) and len(top)==len(np.unique(top))<=3
    ids=ctx['ids'];candidates=len(indices)
    rec=dict(g=ctx['g'],row=ctx['row'],method='D_'+name,seed=11,
      score=float(max(y*y-best*best,0.)),tol_ok=int(y-best>tau(y)),group=n,top='|'.join(ids[top]),
      amplitudes='|'.join(map(str,d)),first=ids[top[0]] if n==1 else '',rate=d[0] if n==1 else '',
      screen='|'.join(ids[indices]) if screen else '',candidates=candidates,swept=m,
      refined=candidates if screen else 0,lower_n=int(np.count_nonzero(raw<0)) if raw is not None else '',
      upper_n=int(np.count_nonzero(raw>.8)) if raw is not None else '',
      raw_winner=raw[ix[0]] if raw is not None and n==1 else '',
      winner_clipped=int(raw[ix[0]]<0 or raw[ix[0]]>.8) if raw is not None and n==1 else '')
    rec.update(ms=ms(st)+other_ms)
    ctx['output'].append(rec)
    return ix,ends,rec['ms']
def row(ctx,t,rho,z,grid,grads,check=None):
    m=len(t);indices=np.arange(m)
    s=perf_counter();y=norm(z);a,b=project(t,rho,z)
    ia,ea,ams=result(ctx,'A0',a,b,indices,y,s)
    for name,c in grid.items():
        s=perf_counter();r,d=piece(c,z)
        ib,eb,dms=result(ctx,name,r,d,indices,y,s)
        if check is not None:
            err=abs(literal(c,z)-r).max()
            assert err<1.e-8,(ctx['g'],name,err)
            check[name+'_projection_error']=err
        if name=='gridA':continue
        cap=max(set(ea)&set(eb)&set(range(11)))
        for label,ind,elapsed in [('A10_'+name,ia,ams),(name+'10',ib,dms)]:
            s=perf_counter();sub=ind[:cap]
            ar,ad=project(t[sub],rho[sub],z)
            result(ctx,label,ar,ad,sub,y,s,elapsed,screen=True)
    for name,grad in grads.items():
        s=perf_counter();b,d,raw=step(t,rho,z,grad)
        result(ctx,'step'+name,b,d,indices,y,s,raw=raw)
def prepare(x,data,g,stats,sig):
    rho=x['rho'];m=len(rho);scale=np.sqrt(2)*sig
    tt=(x['T']/scale).reshape(m,-1)
    u=np.arange(9)[:,None]/10
    st=perf_counter()
    grids={'gridA':curve(tt[None]*(u/(1-u*rho))[:,:,None])}
    grads={'A':tt/(1-.05*rho[:,None])**2}
    stats['A_pre_ms']=ms(st)
    for k,name in [('D0','0a'),('B11','B11')]:
        st=perf_counter()
        grid=(data[k+'_delta']/scale).reshape(9,m,-1)
        grids[name]=curve(grid)
        grad=(data[k+'_grad']/scale).reshape(m,-1)
        grads[name]=grad
        strong=norm(grads['A'],axis=1)>1.e-7
        rev=np.einsum('ij,ij->i',grad,grads['A'])<0.
        stats[name+'_pre_ms']=ms(st)
        stats[name+'_nonweak']=int(strong.sum())
        stats[name+'_reverse']=int((rev&strong).sum())
    return tt,grids,grads
def run(h):
    D=h.D;T=h.T;out=D/'pred';rows=[];cost=[];mapping={}
    for g in h.GS:
        s=perf_counter()
        source=D/'curves'/(g+'.npz');meta=h.obj(source.with_suffix('.json'))
        ins=T/f'registry/{g}.npz';digest=h.sha(source)
        ev=h.obj(D/'logs'/('library_'+meta['stamp']+'.json'))
        assert ev['ok'] and ev['blocked']==0 and g in ev['results']['graphs']
        assert meta['sha']==digest and meta['g']==g and meta['source']==h.sha(ins)
        assert all(meta[k]==h.sha(D/f) for k,f in [('run','run.py'),('plan','plan.md'),('frozen','frozen.py')])
        mapping[g]=digest
        data=h.load(source)
        x=h.load(ins,'T rho pick sigma member_ids'.split())
        v=h.load(T/f'replay/{g}.npz')
        assert set(v)=={'delta_mm','valid','sigma_mm'}
        n=len(v['valid']);m=len(x['rho'])
        assert v['valid'].dtype==bool and v['valid'].all() and v['delta_mm'].dtype==np.float64
        assert v['delta_mm'].shape==(n,len(x['pick']),2)==v['valid'].shape and v['sigma_mm'].shape==(n,2)
        assert np.isfinite(v['delta_mm']).all() and v['sigma_mm'].dtype==np.float64
        load_ms=ms(s)
        cache={};st=perf_counter()
        for j in range(n):
            sig=v['sigma_mm'][j]
            assert np.array_equal(sig,x['sigma']) or (sig==.01).all()
            key=tuple(sig)
            test=None
            if key not in cache:
                test=dict(g=g,first_row=j,sigma_C06=sig[0],sigma_WX=sig[1],read_ms=load_ms if not cache else 0.)
                cache[key]=prepare(x,data,g,test,sig)
                cost.append(test)
            t,grid,grads=cache[key]
            z=(v['delta_mm'][j]/(np.sqrt(2)*sig)).ravel()
            ctx=dict(g=g,row=j,members=m,ids=x['member_ids'],output=rows)
            row(ctx,t,x['rho'],z,grid,grads,test)
        print(g,round(ms(st),2),len(rows),flush=True)
        del cache,t,grid,grads,data
    assert len(rows)==11*2436 and len({(q['g'],q['row'],q['method']) for q in rows})==len(rows)
    h.table(out/'anonymous.csv',rows)
    h.table(out/'setup.csv',cost)
    submit=dict(time=h.now(),rows=len(rows),graphs=len(mapping),curves=mapping,
       anonymous=h.sha(out/'anonymous.csv'),setup=h.sha(out/'setup.csv'),source=h.sha(D/'inverse.py'),
       run=h.sha(D/'run.py'),plan=h.sha(D/'plan.md'),stamp=h.stamp)
    h.dump(out/'submit.json',submit)
    return dict(rows=len(rows),receipt=h.sha(out/'submit.json'))
