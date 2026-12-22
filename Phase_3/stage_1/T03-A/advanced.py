"""T03-A FP64 nuisance and joint-pair diagnostics. No target or calibration data in inference."""
import time
from observations import inference
import csv
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

OUT=Path('adv')
TICK=time.perf_counter
GOLD=32
LOOP=24
TOL=1.e-7

def need(flag,msg):
    if not flag:raise ValueError(msg)

def load(file):
    with np.load(file,allow_pickle=False) as a:
        if str(file).startswith('registry/'):
            allow='connectivity xyz_m length_m area_m2 E_Pa fixed force member_ids pick T rho sigma base alt_T alt_base alt_rho'.split()
            return {k:a[k] for k in allow if k in a}
        if str(file).startswith('nn/'):return dict(B_logits=a['B_logits'])
        if str(file).startswith('targets/'):return dict(i=a['i'])
        return dict(a)

def table(file,rows):
    with (OUT/file).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def save(file,data):
    with (OUT/file).open('xb') as f:np.savez_compressed(f,**data)

def observations(g,x):
    obs=inference(g,x)
    return obs['delta_mm'],obs['sigma_mm']

def nuisance(y0,t0,b0,maximum):
    # Given option h, y0 is the difference minus the change of the healthy base.
    # For one fixed damage coefficient c, solve the 2-D box QP in the two
    # standardized nuisance parameters separately for each load.
    q=3/np.sqrt(2)
    kappa=1+q*q*y0.shape[1]
    def build(y,t,b):
        tt=np.sum(t*t,axis=1)
        st=np.sum(t,axis=1)
        bt=t@b
        ss=b.sum()
        bb=b@b
        yy=(y*y).sum(axis=1)[:,None]
        sy=y.sum(axis=1)[:,None]
        yt=y@t.T
        by=(y@b)[:,None]
        def loss(c,params=False):
            # penalty = load_fraction^2/0.05^2 + offset^2/(3sigma)^2
            tt_c=c*tt
            h=1+.0025*(bb+c*(2*bt+tt_c))
            u=.05*q*(ss+c*st)
            v=.05*(by+c*(yt-bt-tt_c))
            w=q*(sy-c*st)
            x_uc=(kappa*v-u*w)/(h*kappa-u*u)
            # First solve with x restricted and drift unbounded, then clip
            # the minimizing drift of the partial convex objective and refit x.
            z=np.clip((w-u*np.clip(x_uc,-1,1))/kappa,-1,1)
            x=np.clip((v-u*z)/h,-1,1)
            if params:return x,z
            return yy+c*(tt_c-2*yt)+x*(h*x+2*u*z-2*v)+z*(kappa*z-2*w)
        return loss
    fa,fb=[build(y0[:,:,j],t0[:,:,j],b0[:,j]) for j in range(2)]
    def loss(c):return fa(c)+fb(c)
    # Explicit 0,4 other grid points and local golden-section refinement.
    healthy=np.maximum(loss(0.),0.)
    best=healthy.copy()
    arg=np.zeros_like(best)
    radius=.25*maximum
    for k in range(1,5):
        c=k*radius
        f=loss(c)
        arg=np.where(f<best,c,arg)
        best=np.minimum(best,f)
    left=np.maximum(0.,arg-radius)
    right=np.minimum(maximum,arg+radius)
    r=(np.sqrt(5.)-1)/2
    low=right-r*(right-left)
    high=left+r*(right-left)
    fl,fh=loss(low),loss(high)
    for j in range(GOLD):
        go=fl<fh
        left=np.where(go,left,low)
        right=np.where(go,high,right)
        point=np.where(go,right-r*(right-left),left+r*(right-left))
        f=loss(point)
        low,high=np.where(go,point,high),np.where(go,low,point)
        fl,fh=np.where(go,f,fh),np.where(go,fl,f)
    for c,f in [(low,fl),(high,fh)]:
        arg=np.where(f<best,c,arg)
        best=np.minimum(best,f)
    need(np.isfinite(best).all() and best.min()>-1.e-7,'profile numeric error')
    return np.maximum(best,0.),arg,healthy[:,0]

def proposal(r,tol):
    # Complete residual tie groups only. Use all residuals to count the group.
    indices=np.argpartition(r,3)[:4]
    indices=indices[np.argsort(r[indices])]
    k=0
    while k<3:
        stop=int(np.count_nonzero(r<=r[indices[k]]+tol))
        if k==0:first=stop
        if stop>3:break
        k=stop
    return indices[:k],first,indices[0]

def fit1(x,delta,sigma):
    scale=np.sqrt(2)*sigma
    z=delta/scale
    options=[]
    for prefix in ('','alt_'):
        base=x[prefix+'base']
        rho=x[prefix+'rho']
        t=x[prefix+'T']/scale
        y=z-(base-x['base'])/scale
        val,c,health=nuisance(y,t,base/scale,1/(1.25-rho))
        options.append((val,np.clip(c/(1+rho*c),0.,.8),health))
    (q0,d0,h0),(q1,d1,h1)=options
    use=q1<q0
    val=np.minimum(q0,q1)
    health=np.minimum(h0,h1)
    ind=np.full((len(z),3),-1,dtype=int)
    rate=np.zeros((len(z),3))
    group=np.zeros(len(z),dtype=int)
    choice=np.full((len(z),3),-1,dtype=int)
    signal=np.linalg.norm(z,axis=(1,2))
    top_cost=val.min(axis=1)
    score=np.maximum(health-top_cost,0.)
    for j in range(len(z)):
        tol=TOL+1.e-10*signal[j]
        ix,count,_=proposal(np.sqrt(val[j]),tol)
        group[j]=count
        l=len(ix)
        ind[j,:l]=ix
        rate[j,:l]=np.where(use[j,ix],d1[j,ix],d0[j,ix])
        choice[j,:l]=use[j,ix]
        if np.sqrt(health[j])-np.sqrt(top_cost[j])<=tol:score[j]=0.
    return dict(score=score,top=ind,d=rate,group=group,support=choice,
                health_support=(h1<h0).astype(int),health_loss=health,damage_loss=top_cost)

def a1():
    OUT.mkdir(exist_ok=True)
    cost=[]
    for k in range(25):
        g='%02d'%k
        start=TICK()
        x=load('registry/'+g+'.npz')
        delta,sig=observations(g,x)
        rows=len(delta)
        m=len(x['rho'])
        block=max(1,20000//m)
        out={}
        cpu=TICK()
        for sigma in np.unique(sig,axis=0):
            where=np.flatnonzero(np.all(sig==sigma,axis=1))
            for j in range(0,len(where),block):
                sl=where[j:j+block]
                t=TICK()
                fit=fit1(x,delta[sl],sigma)
                fit['ms']=np.full(len(sl),1.e3*(TICK()-t)/len(sl))
                for key,val in fit.items():
                    if key not in out:out[key]=np.empty((rows,)+val.shape[1:],dtype=val.dtype)
                    out[key][sl]=val
        end=TICK()
        save(g+'.npz',out)
        cost.append(dict(g=g,rows=rows,prep_read_ms=1.e3*(cpu-start),compute_ms=1.e3*(end-cpu),
                    block=block,support_options=2,members=m,profiles_per_member=7+GOLD,
                    member_profiles=rows*2*m*(7+GOLD),p50_block_ms_per_row=np.median(out['ms']),
                    p95_block_ms_per_row=np.percentile(out['ms'],95)))
        print('A1',g,rows,round(end-cpu,2),flush=True)
    table('cost.csv',cost)
    return dict(graphs=len(cost),rows=sum(r['rows'] for r in cost),
                compute_seconds=sum(r['compute_ms'] for r in cost)/1000)

def assemble(x):
    pair=x['connectivity']
    n=x['xyz_m'].size
    f=np.setdiff1d(np.arange(n),x['fixed'])
    k=x['area_m2']*x['E_Pa']/x['length_m']
    vec=(x['xyz_m'][pair[:,1]]-x['xyz_m'][pair[:,0]])/x['length_m'][:,None]
    col=(3*pair[:,:,None]+np.arange(3)).reshape(-1)
    b=sparse.csr_matrix((np.c_[-vec,vec].ravel(),col,np.arange(0,len(col)+1,6)),shape=(len(k),n))[:,f]
    vf=np.searchsorted(f,3*x['pick']+2)
    need(np.array_equal(f[vf],3*x['pick']+2),'fixed sensor Z')
    F=x['force'].reshape(2,-1).T[f]
    def solve(w):
        return splu((b.T@sparse.diags(w)@b).tocsc())
    fac=solve(k)
    u=fac.solve(F)
    N=k[:,None]*(b@u)
    U=fac.solve(b.T.toarray())
    H=b@U
    V=1000*U[vf].T
    need(np.allclose(V[:,:,None]*N[:,None,:],x['T'],atol=1.e-8,rtol=1.e-8),'axial template')
    need(np.allclose(u[vf]*1.e3,x['base'],atol=1.e-8,rtol=1.e-8),'base check')
    need(np.allclose(np.diag(H)*k,x['rho'],atol=1.e-9,rtol=1.e-9),'rho check')
    def direct(i,j,d1,d2):
        w=k.copy()
        w[[i,j]]*=1-np.array([d1,d2])
        return (solve(w).solve(F)-u)[vf]*1000
    return (k,H,V,N),direct

def combine(x,mat,ab,scale):
    # c=d/(1-rho*d), joint increment=(c1*A+c2*B+c1*c2*C)/(1-z*c1*c2).
    k,H,V,N=mat
    i,j=ab.T
    h=.5*(H[i,j]+H[j,i])
    interaction=(k[i,None,None]*V[i,:,None]*N[j,None,:]+k[j,None,None]*V[j,:,None]*N[i,None,:])*h[:,None,None]
    view=lambda a:(a/scale).reshape(len(i),-1)
    a,b,c=view(x['T'][i]),view(x['T'][j]),view(interaction)
    z=h*h*k[i]*k[j]
    r,s=x['rho'][i],x['rho'][j]
    need(np.min((1.25-r)*(1.25-s)-z)>1.e-10,'two-rod stability')
    return a,b,c,z,r,s

def dot(a,b):
    return np.einsum('ij,ij->i',a,b)

def predict(pack,h,l):
    a,b,c,z,r,s=pack
    return (h[:,None]*a+l[:,None]*b+(h*l)[:,None]*c)/(1-z*h*l)[:,None]

def grid(z0,pack,values):
    a,b,c,z,r,s=pack
    best=np.full(len(a),np.inf)
    u=np.zeros(len(a))
    v=np.zeros(len(a))
    for x in values:
        h=x/(1-r*x)
        for y in values:
            l=y/(1-s*y)
            e=predict(pack,h,l)-z0
            loss=dot(e,e)
            keep=loss<best
            u=np.where(keep,h,u)
            v=np.where(keep,l,v)
            best=np.minimum(best,loss)
    return best,u,v

def joint(z0,pack,steps=LOOP):
    # Exact bounded one-coordinate minimization, from identical coarse grid
    # starts in both update orders. No trust in derivative estimates needed.
    a,b,c,z,r,s=pack
    best,u,v=grid(z0,pack,(0.,.1,.25,.5,.8))
    def update(l,r,a,b):
        den=1.25-r-z*l
        curve=a+l[:,None]*(c+(z*l)[:,None]*b)
        q=dot(curve,curve)
        p=dot(curve,z0-l[:,None]*b)
        value=np.divide(p,q,out=np.zeros_like(q),where=q>(TOL*den)**2)
        value=np.clip(value,0.,1/den)
        return value/(1+z*l*value)
    h,l=u.copy(),v.copy()
    w,t=u.copy(),v.copy()
    for _ in range(steps):
        h=update(l,r,a,b)
        l=update(h,s,b,a)
        t=update(w,s,b,a)
        w=update(t,r,a,b)
    for m,n in ((h,l),(w,t)):
        e=predict(pack,m,n)-z0
        f=dot(e,e)
        u=np.where(f<best,m,u)
        v=np.where(f<best,n,v)
        best=np.minimum(best,f)
    return np.sqrt(best),np.clip(np.column_stack((u/(1+r*u),v/(1+s*v))),0.,.8)

def complete(r,tol):
    # Only complete tie groups are eligible. Input may be padded with inf.
    ends={0}
    j=0
    while j<min(10,len(r)) and np.isfinite(r[j]):
        stop=int(np.searchsorted(r,r[j]+tol,side='right'))
        if stop>10:break
        ends.add(stop)
        j=stop
    return ends

def shortlist(a0,logits,j):
    order=a0['order'][j]
    vals=a0['resid'][j].copy()
    vals[order<0]=np.inf
    need(np.all(vals[:-1]<=vals[1:]+1.e-12) and np.isfinite(logits).all(),'candidate order')
    b=np.argsort(-logits)
    ends=complete(vals,TOL+1.e-10*a0['d0'][j])
    ends_b=complete(-logits[b],TOL+1.e-10*np.max(np.abs(logits)))
    m=max(ends&ends_b)
    return order[:m],b[:m]

def pair_record(x,mat,z,scale,indices):
    cover=np.full(10,-1,int)
    cover[:len(indices)]=indices
    a=np.full(2,-1,int)
    d=np.full(2,0.)
    union=np.full(3,-1,int)
    group=0
    score=0.
    count=len(indices)*(len(indices)-1)//2
    if count:
        ab=indices[np.column_stack(np.triu_indices(len(indices),1))]
        r,h=joint(z,combine(x,mat,ab,scale))
        need(np.isfinite(r).all() and np.all(np.isfinite(h)),'joint fit')
        d0=np.linalg.norm(z)
        tol=TOL+1.e-10*d0
        if d0-r.min()>tol:
            score=max(0.,float(z@z-r.min()**2))
            tie=(r<=r.min()+tol)
            group=int(tie.sum())
            if np.all(h[tie]>1.e-8):
                pool=np.unique(ab[tie])
                if len(pool)<=3:union[:len(pool)]=pool
                if group==1:
                    a[:]=ab[tie][0]
                    d[:]=h[tie][0]
    return dict(screen=cover,top=a,d=d,score=score,union=union,group=group,count=count)

def pairs():
    OUT.mkdir(exist_ok=True)
    cost=[]
    for g in ('00','25'):
        start=TICK()
        x=load('registry/'+g+'.npz')
        delta,sig=observations(g,x)
        a0=load('a0/'+g+'.npz')
        logits=load('nn/'+g+'.npz')['B_logits'].astype(float)
        need(logits.shape==(len(delta),len(x['rho'])),'B shape')
        stamp=TICK()
        mat,_=assemble(x)
        timer=TICK()
        out={}
        for j in range(len(delta)):
            tick=TICK()
            scale=np.sqrt(2)*sig[j]
            z=(delta[j]/scale).ravel()
            choices=shortlist(a0,logits[j],j)
            arrange=1.e3*(TICK()-tick)
            for method,subset in zip(('A','C'),choices):
                t=TICK()
                result=pair_record(x,mat,z,scale,subset)
                result['ms']=arrange+1.e3*(TICK()-t)
                for field,value in result.items():
                    out.setdefault(method+'_'+field,[]).append(value)
        end=TICK()
        need(out['A_count']==out['C_count'],'pair budget')
        save('pair_'+g+'.npz',out)
        cost.append(dict(g=g,rows=len(delta),read_ms=1.e3*(stamp-start),kernel_ms=1.e3*(timer-stamp),
                      paired_ms=1.e3*(end-timer),pairs_each=sum(out['A_count']),
                      low_budget=sum(c<45 for c in out['A_count']),zero_budget=sum(c==0 for c in out['A_count']),
                      grid_per_pair=25,coordinate_per_pair=LOOP*4,
                      A_p50=np.median(out['A_ms']),A_p95=np.percentile(out['A_ms'],95),
                      C_p50=np.median(out['C_ms']),C_p95=np.percentile(out['C_ms'],95)))
        print('pairs',g,cost[-1],flush=True)
    table('pair_cost.csv',cost)
    return dict(rows=sum(row['rows'] for row in cost),pairs_each=sum(row['pairs_each'] for row in cost))

def check_profile(x,i):
    # Independent constrained LS for the maximizing candidate c and healthy c=0.
    from scipy.optimize import lsq_linear
    scale=np.sqrt(2)*x['sigma']
    rows=[]
    for prefix in ('','alt_'):
        t=x[prefix+'T'][i:i+1]/scale
        b=x[prefix+'base']/scale
        r=x[prefix+'rho'][i:i+1]
        values=np.array([0.,.1,.25,.31])
        changes=np.array([[0,0],[.05,-.05],[-.02,.01],[.07,-.09]])
        offsets=np.array([[0,0],[2,-2],[-1,1],[-5,6]])
        samples=(b+t*values[:,None,None]/(1-r*values[:,None,None]))*(1+changes[:,None,:])+offsets[:,None,:]/np.sqrt(2)
        y=samples-b
        fitted,c,health=nuisance(y,t,b,1/(1.25-r))
        for j in range(len(y)):
            for tag,coef,target in [('healthy',0.,health[j]),('profile',c[j,0],fitted[j,0])]:
                sq=0.
                for l in range(2):
                    h=b[:,l]+coef*t[0,:,l]
                    aug=np.vstack([np.column_stack([.05*h,np.full(len(h),3/np.sqrt(2))]),np.eye(2)])
                    z=np.r_[y[j,:,l]-coef*t[0,:,l],0.,0.]
                    fac=lsq_linear(aug,z,bounds=(-1,1),method='bvls',tol=1.e-13)
                    need(fac.success,'box solver')
                    sq+=2*fac.cost
                err=abs(sq-target)
                need(err<=1.e-7+1.e-10*sq,'nuisance QP')
                rows.append(dict(option=prefix or 'nominal',scenario=j,check=tag,coefficient=coef,
                       cost=target,independent=sq,abs_error=err))
    table('profile_check.csv',rows)
    return len(rows),max(r['abs_error'] for r in rows)

def diagnostic():
    OUT.mkdir(exist_ok=True)
    started=TICK()
    x=load('registry/00.npz')
    fit=load('targets/00.npz')
    pool=np.unique(fit['i'])
    pool=pool[pool>=0]
    need(len(pool)>=2,'two distinct fitting members')
    p=np.sqrt(2)*x['sigma']
    T=(x['T'][pool]/p).reshape(len(pool),-1)
    # Pick a visibly independent pair from the fitting members only, using
    # the largest 2-D template Gram determinant. This is a mapping control.
    G=T@T.T
    volume=np.outer(np.diag(G),np.diag(G))-G*G
    u,v=np.unravel_index(np.argmax(np.triu(volume,1)),volume.shape)
    need(volume[u,v]>1.e-16,'no independent pair')
    i,j=pool[[u,v]]
    qchecks,qerr=check_profile(x,i)
    ab=np.array([[i,j]])
    mat,direct=assemble(x)
    pack=combine(x,mat,ab,p)
    rows=[]
    m=len(x['rho'])
    for case,(d,e) in enumerate(((.10,.25),(.17,.32))):
        tic=TICK()
        truth=(direct(i,j,d,e)/p).ravel()
        first,second=pack[4:]
        z=predict(pack,d/(1-first*d),e/(1-second*e))[0]
        error=float(np.linalg.norm(z-truth))
        need(error<1.e-7,'direct rank-2 check')
        r,h=joint(truth,pack)
        rate_error=float(np.max(abs(h[0]-[d,e])))
        need(rate_error<1.e-5 and r[0]<1.e-5,'known-pair diagnostic')
        nt=(x['T']/p).reshape(m,-1)
        num=nt@truth
        den=dot(nt,nt)
        c=np.clip(np.divide(num,den,out=np.zeros_like(num),where=den>1.e-14),0,1/(1.25-x['rho']))
        single=np.linalg.norm(truth-nt*c[:,None],axis=1)
        order=np.argsort(single)
        count=max(complete(single[order],TOL+1.e-10*np.linalg.norm(truth)))
        screen=order[:count]
        rec=pair_record(x,mat,truth,p,screen)
        full_n=0
        opt=tied=found=None
        if case==0:
            pairs_all=np.column_stack(np.triu_indices(m,1))
            full_n=len(pairs_all)
            sq=[]
            for start in range(0,full_n,2048):
                chunk=pairs_all[start:start+2048]
                obj=grid(truth,combine(x,mat,chunk,p),(.10,.25))[0]
                sq.append(obj)
            allr=np.sqrt(np.concatenate(sq))
            opt=float(allr.min())
            tol=TOL+1.e-10*np.linalg.norm(truth)
            tied=int(np.count_nonzero(allr<=opt+tol))
            found=int(np.any(np.all(pairs_all[allr<=opt+tol]==ab[0],axis=1)))
            need(found==1 and opt<=tol,'grid coverage')
        rows.append(dict(g='00',case=case,i=int(i),j=int(j),id_i=x['member_ids'][i],id_j=x['member_ids'][j],
            d_i=d,d_j=e,rank2_error=error,known_residual=r[0],estimated_i=h[0,0],estimated_j=h[0,1],
            max_abs_d_error=rate_error,members=m,full_grid_pairs=full_n,grid_predictions=4*full_n,
            grid_min_residual=opt,grid_ties=tied,true_pair_in_min_group=found,
            A0_budget=count,A0_pairs=rec['count'],A0_retained=int(i in screen and j in screen),
            A0_pair_hit=int(i in rec['union'] and j in rec['union']),ms=1.e3*(TICK()-tic)))
    table('diagnostic.csv',rows)
    return dict(rows=len(rows),profiles=qchecks,profile_error=qerr,grid_pairs=rows[0]['full_grid_pairs'],
                rank2_error=max(q['rank2_error'] for q in rows),rate_error=max(q['max_abs_d_error'] for q in rows),
                seconds=TICK()-started)
