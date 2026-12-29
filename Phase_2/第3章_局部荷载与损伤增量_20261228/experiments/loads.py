"""Additional fixed development loads. Only coordinates, restraints and chord labels are used."""
from common import *
def design(x):
    p=x['xyz_m'];c=x['connectivity'];roles=x['member_role'];n=len(p)
    z=np.unique(c[roles=='upper_chord'])
    b=np.unique(c[roles=='lower_chord'])
    xyz=(p[:,:2]-p[:,:2].min(0))/np.ptp(p[:,:2],axis=0)
    free=np.zeros_like(p,dtype=bool);free.ravel()[x['free']]=True
    ok=free.all(1)
    def nearest(u,v,top=True):
        ix=z if top else b
        ix=ix[ok[ix]]
        return ix[np.argmin(np.sum((xyz[ix]-[u,v])**2,axis=1))]
    ans=[];names=[];audit=[]
    def submit(name,v):
        V=np.array(v,dtype=float);V[~free]=0.
        a=norm(V,axis=1);assert np.isfinite(a).all() and a.sum()>0
        V*=1000/a.sum()
        assert abs(norm(V,axis=1).sum()-1000.)<1.e-9
        assert not np.any(V.ravel()[x['fixed']])
        ans.append(V.ravel());names.append(name)
        audit.append(dict(key=name,loaded=int(sum(a>0)),sumnorm_N=norm(V,axis=1).sum(),
             Fx_N=V[:,0].sum(),Fy_N=V[:,1].sum(),Fz_N=V[:,2].sum(),force_norm=norm(V),
             resultant=norm(V.sum(0)),moment_Nm=norm(np.cross(p,V).sum(0)),max_N=max(norm(V,axis=1)),
             max_node=int(x['node_ids'][norm(V,axis=1).argmax()])))
    for i,(u,v,d) in enumerate([(.27,.58,[.35,-.24,-1]),(.76,.37,[-.5,.33,1])],1):
        R=np.zeros_like(p);R[nearest(u,v)]=d
        submit(f'oblique{i}',R)
    e=c[(roles=='upper_chord') & ok[c].all(axis=1)]
    for i,(u,v,d) in enumerate([(.43,.34,[0,0,1]),(.62,.68,[1,-.75,.3])],1):
        a,b1=e[np.argmin(norm(xyz[e].mean(1)-[u,v],axis=1))]
        R=np.zeros_like(p);R[a]=d;R[b1]=-np.array(d)
        submit(f'dipole{i}',R)
    for i,(u,v,d) in enumerate([(.4,.45,[1,.2,0]),(.87,.73,[-.3,1,0])],1):
        R=np.zeros_like(p);R[nearest(u,v,False)]=d
        submit(f'lower{i}',R)
    for i,(mx,my) in enumerate([(4,2),(3,3)],1):
        R=np.zeros_like(p)
        for a in range(mx):
            for b1 in range(my):
                dx=(a+.4)/mx;dy=(b1+.6)/my
                R[nearest(dx,dy)] += [(-1)**a*.4,.12*(a-b1),(-1)**(a+b1)]
        submit(f'cluster{i}',R)
    u,v=xyz[z].T
    for i in (1,2):
        R=np.zeros_like(p)
        if i==1:
            val=(np.exp(-((v-.48*u-.22)/.072)**2)-.65*np.exp(-((v-.48*u-.48)/.065)**2))
            R[z,2]=val
        else:
            val=np.cos(5*np.pi*u)*np.sin(3*np.pi*v)
            R[z]=np.stack((.4*val-.2*u*v,.2*val,np.sin(2*np.pi*v)*.6+val),axis=-1)
        submit(f'field{i}',R)
    for i,w in enumerate([[.26,-.34,0,0,-.15,0,0,.25,.2,0],[0,.2,0,-.25,0,.15,.19,0,0,-.4]],1):
        submit(f'mixed{i}',(np.array(w)@np.stack(ans[:10])).reshape(p.shape))
    assert len(ans)==len(set(names))==12
    A=np.stack(ans)
    assert np.linalg.matrix_rank(A[:10])==10
    return names,A,audit
def main(out):
    assert_fresh(out)
    log=[];ix=[]
    for t in TAGS:
        x=get(t);labels,A,rows=design(x)
        path=out/(t+'.npz')
        np.savez_compressed(path,keys=labels,F=A)
        ix.append(dict(tag=t,sha=sha(path),n=len(A),force_rank=np.linalg.matrix_rank(A)))
        log.extend(dict(tag=t,**q) for q in rows)
    table(out/'loads.csv',log);table(out/'index.csv',ix)
    print(len(log),'new load cases per existing development inputs',len(ix))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
