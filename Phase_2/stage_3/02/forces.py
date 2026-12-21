"""Constructive grid integration and independent clipped-polygon audit."""
from setup02 import *
from Phase_2.src.p2_mechanics.loads import _clip
from scipy.spatial.distance import pdist,squareform

def grid(t,x):
    xyz=x['xyz_m']
    m,n=[int(records[t][k]) for k in ('m','n')]
    ids=np.unique(x['connectivity'][x['member_role']=='upper_chord'])
    plan=xyz[ids,:2]
    uv=(plan-plan.min(0))/np.ptp(plan,axis=0)
    ij=np.rint(uv*[m,n]).astype(int)
    assert np.max(abs(ij-uv*[m,n]))<1e-10
    mat=np.full((m+1,n+1),-1)
    mat[tuple(ij.T)]=ids
    assert (mat>=0).all() and len(ids)==mat.size
    mask=np.zeros_like(xyz,dtype=bool)
    a,b=ij.T
    l=(a==0)|(a==m);r=(b==0)|(b==n)
    fam=records[t]['family']
    mask[ids]=np.stack(((a==0)&(b==0),r,r) if fam=='C1' else (l&r,l&r,l|r if fam=='C2' else l&r),axis=1)
    assert np.array_equal(np.flatnonzero(mask),x['fixed']) and np.array_equal(np.flatnonzero(~mask),x['free'])
    return mat

def calculate(t,x):
    xyz=x['xyz_m'];edge=x['connectivity'];mat=grid(t,x);m,n=np.array(mat.shape)-1
    i,j=np.indices((m,n)).reshape(2,-1)
    a,b,c,d=mat[i,j],mat[i+1,j],mat[i+1,j+1],mat[i,j+1]
    ids=np.array([a,b,c,a,c,d]).T.reshape(-1,3)
    nodes=xyz[ids]
    av=np.cross(nodes[:,1]-nodes[:,0],nodes[:,2]-nodes[:,0])/2
    span=np.ptp(xyz,axis=0)[:2]
    assert min(av[:,2])>0 and abs(av[:,2].sum()/span.prod()-1)<1e-12
    # Independent surface traversal in cell order and projected chart.
    face=np.array([f for h,g in product(range(m),range(n)) for f in
           ((mat[h,g],mat[h+1,g],mat[h+1,g+1]),(mat[h,g],mat[h+1,g+1],mat[h,g+1]))])
    v=xyz[face]
    u1,u2,u3=(v[:,1]-v[:,0]).T;v1,v2,v3=(v[:,2]-v[:,0]).T
    ar=np.column_stack((u2*v3-u3*v2,u3*v1-u1*v3,u1*v2-u2*v1))/2
    uv=(v[:,:,:2]-xyz[:,:2].min(0))/span
    full=np.full(ids.shape,1/3)
    def prefix(axis,r):
        # Similar corner triangles, integrated using the three shape functions at their centroid.
        start=np.repeat((i,j)[axis],2)
        z=np.clip(r*(m,n)[axis]-start,0,1)[:,None]
        hi=np.tile(([[0,1,1],[0,1,0]],[[0,0,1],[0,1,1]])[axis],(m*n,1))
        inc=hi.sum(1)[:,None]==2
        h=np.where(inc,z,1-z)
        part=h*h*(h/3+(1-h)*np.where(inc,1-hi,hi))
        w=np.where(inc,part,full-part)
        # Clip physically measured faces, no lattice fraction used for the cut.
        level=uv[:,:,axis]-r
        q=np.zeros_like(w)
        q[level.max(1)<=0]=1/3
        for ix in np.flatnonzero((level.min(1)<0)&(level.max(1)>0)):q[ix]=_clip(level[ix])
        return w,q
    def band(axis,r,center):
        w,q=prefix(axis,(1+r)/2 if center else r)
        if center:
            w0,q0=prefix(axis,(1-r)/2);w-=w0;q-=q0
        assert w.min()>=-1e-14 and w.max()<=1/3+1e-14
        assert abs(av[:,2]@w.sum(1)/span.prod()-r)<1e-12
        return w,q
    audits=[]
    def audit(k,f,g,mt=None):
        s=norm(g,axis=1).sum();assert s>0
        target=np.cross(xyz,g).sum(0) if mt is None else mt
        h=f.sum(0);moment=np.cross(xyz,f).sum(0)
        er=check(f,g,(t,k,'nodes'))
        ef=norm(h-g.sum(0))/s;em=norm(moment-target)/(s*span.max())
        assert max(ef,em)<1e-10,(t,k,ef,em)
        audits.append(dict(tag=t,part=k,node_rel=er,force_scaled=ef,moment_scaled=em,
                    **dict(zip(('Fx','Fy','Fz','Mx','My','Mz'),np.r_[h,moment]))))
        return f
    def integrate(key,w,q,density):
        F=np.zeros_like(xyz)
        np.add.at(F,ids.ravel(),(density(av)[:,None,:]*w[:,:,None]).reshape(-1,3))
        G=density(ar)
        ref=np.stack([np.bincount(face.ravel(),(q*p[:,None]).ravel(),minlength=len(xyz)) for p in G.T],axis=1)
        moment=np.cross(np.einsum('fi,fij->fj',q,v),G).sum(0)
        return audit(key,F,ref,moment)
    Z=np.array([0.,0.,1.])
    def pressure(key,p,pair=(full,full)):
        return integrate(key,*pair,lambda av:p*av[:,2,None]*Z)
    g=x['gravity_m_s2']
    assert np.array_equal(g,[0.,0.,-9.81]) and np.all(x['ball_mass_kg']==5) and np.all(x['other_mass_kg']==2)
    lump=np.bincount(edge.ravel(),np.repeat(x['length_m']*x['density_kg_m3']*x['area_m2']/2,2),minlength=len(xyz))
    ref=np.zeros_like(xyz)
    mass=norm(xyz[edge[:,1]]-xyz[edge[:,0]],axis=1)*x['density_kg_m3']*x['area_m2']
    for idx in edge.T:np.add.at(ref,idx,mass[:,None]*g/2)
    D=audit('bars',lump[:,None]*g,ref,np.cross(xyz[edge].mean(1),mass[:,None]*g).sum(0))
    for k,vv in [('ball',5),('other',2)]:D=D+audit(k,x[k+'_mass_kg'][:,None]*g,np.tile(vv*g,(len(xyz),1)))
    base=dict(D=D+pressure('roof',-300),Lr=pressure('live',-500),
              S_half=pressure('half',-600,band(0,.5,False)),S_full=pressure('full',-600))
    suction=integrate('suction',full,full,lambda a:350*a)
    for k,direction in zip(winds,([1,0,0],[-1,0,0],[0,1,0],[0,-1,0])):
        base[k]=suction+integrate(k+'_h',full,full,lambda a:250*norm(a,axis=1)[:,None]*direction)
    F={k:audit(k,x[source(k)+'_F'],base[k]) for k in B}
    comb=M@np.array(list(F.values())).reshape(8,-1)
    for k,f in zip(C,comb):F[k]=audit(k,x[source(k)+'_F'],f.reshape(-1,3))
    check(x['H__direct_combo__C06_F'],F['C06'],(t,'C06'))
    position={}
    def new(part,ss):
        out={}
        for key,s in ss.items():
            if key in F:continue
            k=s['kind'];name=part+'/'+key
            if k=='coeff':
                force=audit(name,F['D']+s['coef']*F[s['wind']],base['D']+s['coef']*base[s['wind']])
            elif k in ('S','W'):
                pair=band(int(s.get('region')=='center_y'),s['ratio'],s['group']=='Y')
                if k=='S':force=pressure(name,-600,pair)
                else:
                    diff=integrate(name+'_extra',*pair,lambda a:175*a)
                    force=audit(name,F[s['wind']]+diff,base[s['wind']]+diff)
                    if records[t]['family']=='F1':
                        area=-F['Lr'][:,2]/500; extra=diff[:,2]/175
                        assert np.min(extra)>=-1e-12 and np.max(extra-area)<1e-12
                        assert np.max(abs(diff[:,:2]))<1e-10
            else:
                loc=locations(t,part)[key];h,g0=loc['i'],loc['j']
                if k=='patch':
                    mask=np.repeat((i==h)&(j==g0),2)
                    q=full*mask[:,None]
                    area=span.prod()/(m*n)
                    force=pressure(name,-1000/area,(q,full*((uv.mean(1)*[m,n]).astype(int)==[h,g0]).all(1)[:,None]))
                else:
                    idx=mat[h,g0];assert 3*idx+2 in x['free']
                    force=np.zeros_like(xyz);force[idx,2]=-1000
                    pos=xyz[:,:2].min(0)+span*[h/m,g0/n]
                    alt=np.zeros_like(xyz);alt[np.argmin(norm(xyz[:,:2]-pos,axis=1)),2]=-1000
                    audit(name,force,alt)
                    nid=str(x['node_ids'][idx]);loc.update(node_id=nid,collision01=int(any(a['node_id']==nid for a in prior.get(t,[]))),collision_old_C=int(oldC.get(t)==nid))
                position[part,key]=loc
                assert abs(force.sum()+1000)<1e-8
            out[key]=force
        return out
    mixed=new('train',tr)
    F.update(mixed if t in train else new('dev',dv))
    return F,mixed,position,audits

def run(t):
    x=geometry(t);F,mixed,loc,audits=calculate(t,x)
    part=role(t);ss=tr if t in train else dv
    keys=list(ss)+([] if t in train else winds)
    allf=np.array([F[k].ravel() for k in keys])
    free=allf[:,x['free']]
    n=len(keys);out=[]
    for i,key in enumerate(keys):
        s=ss.get(key,dict(group='aux',kind='pure_wind'))
        f=allf[i];g=free[i];v=np.zeros_like(f);v[x['free']]=g
        e=(v.reshape(-1,3)**2).sum(1)
        out.append(dict(**meta(t),key=key,slot0=i if i<50 else '',**{a:b for a,b in s.items() if a!='key'},
            **loc.get((part,key),{}),primary=int(key in primary),sha256=hasharr(f),full_N=norm(f),free_N=norm(g),
            fixed_N=norm(f[x['fixed']]),n_eff=e.sum()**2/(e@e) if e.sum() else '',zero_free=int(norm(g)<=1e-6),
            route='basis' if key in B else 'reconstructed' if key in C or key.startswith('CP_') else 'direct'))
    for field,A in [('full',allf),('free',free)]:
        scale=norm(A,axis=1)
        dist=squareform(pdist(A))/np.maximum(1,np.maximum.outer(scale,scale))
        np.fill_diagonal(dist,np.inf)
        for i in range(n):
            z=dist[i,:50];near=z.argmin()
            out[i].update({field+'_nearest':keys[near],field+'_distance':z[near],field+'_duplicates':'|'.join(keys[j] for j in np.flatnonzero(z<=1e-8))})
        ids=[keys.index(k) for k in C]
        assert abs(dist[np.ix_(ids,ids)].min()-float(load_checks[t][field+'_min']))<1e-10
    root=Path('work')/t
    store(root/'forces.npz',keys=keys,F=allf,reference=np.array([F[k].ravel() for k in B]+[mixed[k].ravel() for k in addtrain]))
    table(root/'loads.csv',out);table(root/'integration.csv',audits)
def batch(ts):
    for i,t in enumerate(ts):
        run(t)
        if i%10==0:print(i,t,flush=True)
if __name__=='__main__':batch(pilot if sys.argv[1]=='pilot' else order[len(pilot):])

