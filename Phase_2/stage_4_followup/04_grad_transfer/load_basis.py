"""Input-only reconstruction of the original training load definitions on a development geometry."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
def indices(x):
    p=x['xyz_m'];ids=np.unique(x['connectivity'][x['member_role']=='upper_chord']);uv=p[ids,:2]
    uv=(uv-uv.min(0))/np.ptp(uv,axis=0);m,n=np.array([len(np.unique(q.round(8))) for q in uv.T])-1
    ij=np.rint(uv*[m,n]).astype(int)
    assert max(abs((ij-uv*[m,n]).flatten()))<1.e-7
    T=np.full((m+1,n+1),-1,dtype=int);T[tuple(ij.T)]=ids
    assert min(T.ravel())>=0 and T.size==len(ids)
    return T
def simulate(t,x,F,C):
    # Reconstruct, using only geometry, original eight fields and reference-only geometry positions.
    p=x['xyz_m'];T=indices(x);m,n=np.array(T.shape)-1;I,J=np.indices((m,n)).reshape(2,-1)
    u,v,w,z=T[I,J],T[I+1,J],T[I+1,J+1],T[I,J+1]
    tri=np.array([u,v,w,u,w,z]).T.reshape(-1,3)
    a,b,c=p[tri].transpose(1,0,2)
    A=np.cross(b-a,c-a)/2
    def surface(r,wind=False,cell=None):
        w=np.full((len(tri),3),1/3)
        if cell is None:
            r0=np.clip(m*r-np.repeat(I,2),0,1)[:,None]
            high=np.tile([[0,1,1],[0,1,0]],(m*n,1));inc=high.sum(1)[:,None]==2
            h=np.where(inc,r0,1-r0)
            v=h*h*(h/3+(1-h)*np.where(inc,1-high,high))
            w=np.where(inc,v,w-v)
            norm_force=175*A if wind else -600*A[:,2,None]*np.array([0,0,1])
        else:
            h,g=cell
            w*=np.repeat((I==h)&(J==g),2)[:,None]
            norm_force=-1000.*A[:,2,None]*np.array([0,0,1])/(A[:,2].sum()/m/n)
        q=np.zeros_like(p);np.add.at(q,tri.ravel(),(w[:,:,None]*norm_force[:,None,:]).reshape(-1,3))
        return q.ravel()
    M=[*F,*(C@F)]
    pos={r['key']:(int(r['i']),int(r['j'])) for r in read(S/'02/positions.csv') if r['tag']==t and r['position_group']=='train'}
    for r in read(S/'02/load_plan.csv'):
        if r['part']!='train' or int(r['slot0'])<38:continue
        k=r['key']
        if k.startswith('S'):v=surface(float(r['ratio']))
        elif k.startswith('W'):v=surface(float(r['ratio']),True)+F[2]
        elif k.startswith('L_patch'):v=surface(0,cell=pos[k])
        else:
            v=np.zeros(p.size);v[3*T[pos[k]]+2]=-1000
        M.append(v)
    assert len(M)==50
    return np.stack(M)
def holdout(x):
    # Chapter 4, 4.9.2. Vertical component positive upwards. All selected nodes, including constrained.
    p=x['xyz_m'];top=np.unique(x['connectivity'][x['member_role']=='upper_chord'])
    span=np.ptp(p[:,:2],axis=0);a=span.prod()/len(top);q=(p[top,:2]-p[:,:2].min(0))/span
    v=np.zeros((3,len(p),3));v[0,top[q[:,0]>=.5],2]=-500*a
    v[1,top]=a*(.5+q[:,0:1])*np.array([300/np.sqrt(2),300/np.sqrt(2),400])
    loc=top[norm(q-[.31,.69],axis=1).argmin()];v[2,loc,2]=-1000.
    return v.reshape(3,-1),loc,a
NAMES=['half','oblique','eccentric']
def projection():
    rows=[];tr=view('train');keys,C=coeffs()
    # Reproduce all input fields on the actual training geometries before changing domains.
    audits=[]
    for t in tr.tags:
        x=tr.inputs(t);Y=simulate(t,x,x['F'][:8],C)
        e=norm(Y-x['F'],axis=1)/norm(x['F'],axis=1)
        assert e.max()<1e-9,(t,e.max())
        audits.append(dict(tag=t,max_rel=e.max(),rank=np.linalg.matrix_rank(Y[:,x['free']])))
    table(GRAD/'training_load_audit.csv',audits)
    print('reproduction',max(r['max_rel'] for r in audits))
    lib=view('dev')
    for t in sorted(set(r['tag'] for r in read(GRAD/'pairs.csv'))):
        x=lib.inputs(t);ids=lib.ids(t);h,loc,a=holdout(x);f=x['free']
        F,_=basic(x);H=simulate(t,x,F,C)
        for name,V in [('basic8',F),('Hplus_geometry',H),('development54',x['F'])]:
            G=V[:,f].T;G/=norm(G,axis=0)
            U,s,_=np.linalg.svd(G,full_matrices=False);Q=U[:,s>1e-10*s[0]]
            for k,r in zip(NAMES,h):
                v=r[f];rel=relative(Q@(Q.T@v),v)
                rows.append(dict(tag=t,comparison=name,rank=Q.shape[1],key=k,projected_rel=rel,force_norm=norm(v),
                    upper_area_m2=a,point_node=ids['node_ids'][loc] if k=='eccentric' else '',closest_cosine=max(abs(G.T@v))/norm(v),
                    active_nodes=np.count_nonzero(norm(r.reshape(-1,3),axis=1)),Fz=r[2::3].sum(),free_Fz=r[np.intersect1d(f,np.arange(2,len(r),3))].sum()))
    table(GRAD/'transfer_projection.csv',rows)
    for k in NAMES:
        print(k,min(v['projected_rel'] for v in rows if v['comparison']=='Hplus_geometry' and v['key']==k))
if __name__=='__main__':
    assert jread(GRAD/'trigger.json')['run4B']
    assert all((GRAD/'transfer'/f'{arm}_{s}.pt').exists() for arm in ('Delta','Adjoint') for s in SEEDS)
    projection()
