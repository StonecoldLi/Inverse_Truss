"""Fixed-observation area gradients for nine development structures. No access to test labels."""
from common07 import *
import model03 as b
from scipy.sparse.linalg import splu
import torch as pt
pt.set_default_dtype(pt.float64)
pt.set_num_threads(1)
def ten(a):
    return pt.as_tensor(np.array(a,dtype='float64',copy=True))
def ind(a):
    return pt.as_tensor(np.array(a,dtype='int64',copy=True))
def field(x,F,G,W,da):
    # At a new healthy area k/k_H=1. The only changing global input is EA,
    # together with the inverse EA factor of the global displacement dictionary.
    p=x['xyz_m'];n=len(p);i,j=x['connectivity'].T
    l=x['length_m'];e=(p[j]-p[i])/l[:,None]
    ea=x['E_Pa']*x['area_m2']
    EA=ten(ea)*(1+da)
    k=EA/ten(l);scale=k.mean();ratio=k/scale
    Z0=ten(b.o.code(G,F))[0];g=ten(G['g'])
    g[8]=EA.mean()/6e8-1
    mask=np.zeros(p.size);mask[x['fixed']]=1
    support=mask.reshape(-1,3)
    a0,b0,z=(2*(p-p.min(0))/np.maximum(np.ptp(p,axis=0),1e-9)-1).T
    top=np.zeros(n);top[np.unique(x['connectivity'][x['member_role']=='upper_chord'])]=1
    r=np.zeros_like(F[0]);r[x['free']]=F[0,x['free']];r=r.reshape(n,3)
    deg=np.bincount(np.r_[i,j],minlength=n);dg=np.sqrt(deg[i]*deg[j])
    f=ind(x['free']);c=ind(x['fixed']);u0=ind(i);v0=ind(j)
    components=[[],[],[]];unit=ten(e)
    for h in range(16):
        m=h%4;v=h//4
        axis=np.array([[0,0,1],[1,0,0],[0,1,0],[0,0,1.]])[v]
        fac=1+(0,.25,-.25,.35)[m]*z+.12*(a0*a0+b0*b0-1)*v/3+.15*(top-.5)*v
        u=ten(np.column_stack((r,r@axis))*fac[:,None])
        d=np.full((n,4),(1.,.6,-.35,.25)[m]);d[:,:3]*=(1-.4*support);d[:,3]+=.08*z
        w=(ratio**(0,.5,1,-.5)[v]/ten(dg))[:,None]
        # Independent vector expression for edge kernels, not a sparse block assembly.
        def msg(s,direction):
            vec=s[:,:3];extra=s[:,3:]
            axial=(vec*direction).sum(1,keepdim=True)
            y=(1.,.2,.45,-.1)[m]*vec+((0.,1.7,-1.2,2.)[m]*axial+(.15+.14*m)*extra)*direction
            return pt.cat([y,(.65,.85,-.6,.55)[m]*extra+(.1+.15*v)*axial],1)*w
        for step in range(4):
            u=.68*(ten(d)*u).index_add(0,v0,msg(u[u0],unit)).index_add(0,u0,msg(u[v0],-unit))
        z3=u[:,:3]
        components[0].append((z3*ten(1+.25*z[:,None])).reshape(-1)[f]*4/scale)
        components[2].append((z3*ten(-1-.2*support)).reshape(-1)[c])
        val=((z3[v0]-z3[u0])*unit).sum(1)+(u[u0,3]+u[v0,3])*(.06*v)*(unit[:,2]**2+.15)
        components[1].append(val*ratio)
    L=[pt.stack(t,1) for t in components]
    basis=[ten(G['U'])*(ea.mean()/EA.mean()),ten(G['N']),ten(G['T'])]
    out={}
    for s,w in W.items():
        weights=list(map(ten,w))
        h=(1+pt.tanh(g@weights[1]))*(Z0@weights[0])
        gate=(1+.5*pt.tanh((g@weights[5]).reshape(4,16))).prod(0)
        out[s]=[basis[j]@(h@weights[2+j])+L[j]@(gate*weights[6+j]) for j in range(3)]
        out[s][2]=out[s][2]-ten(F[0,x['fixed']])
    return out
def linear(K):
    return splu(K.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
def main():
    saved={};stats=[];checks=[];uniform=[];gradient_index=[];fd=[]
    cases=read(S/'01/section_B/selection.csv');assert len(cases)==9
    W={}
    for r in read(R/'models.csv'):
        if r['arm']=='B11' and r['mode']=='fixed':
            src=S/r['source'];assert sha(src)==r['sha']
            with np.load(src) as z:W[int(r['seed'])]=[z['w'+str(i)][199] for i in range(9)]
    assert sorted(W)==list(seeds)
    rng=np.random.default_rng(3107)
    for row in cases:
        t=row['tag'];x=b.dev.inputs(t,['C06']);F=x.pop('F')
        assert b.digest(F)==row['force_C06']
        f=x['free'];c=x['fixed'];EA=x['E_Pa']*x['area_m2'];k=EA/x['length_m']
        B,_,K=b.o.matrix(x,k=k);Bf=B[:,f];Bc=B[:,c]
        lu=linear(K)
        u=lu.solve(F[0,f]);N=k*(Bf@u);T=Bc.T@N-F[0,c];fe=[u,N,T]
        ids=b.dev.ids(t)
        observed=[]
        for j,y in enumerate(fe):
            idx=np.where(f%3==2)[0] if j==0 else np.arange(len(y))
            best=max(abs(y[idx]));tie=idx[abs(y[idx])>=best*(1-1e-8)]
            m=int(tie.min());observed.append(m)
            rowids=ids['member_ids'][m] if j==1 else ids['node_ids'][(f if j==0 else c)[m]//3]
            gradient_index.append(dict(tag=t,channel=Q[j],target_row=m,target_id=int(rowids),
                direction='axial' if j==1 else 'XYZ'[(f if j==0 else c)[m]%3],ties=len(tie),baseline=y[m]))
        def target(y):return np.array([z[m] for z,m in zip(y,observed)])
        l=np.zeros(len(f));l[observed[0]]=1
        n=np.zeros_like(k);n[observed[1]]=1
        cols=[np.zeros_like(n),n,Bc[:,[observed[2]]].toarray().ravel()]
        jac=[]
        for j,v in enumerate(cols):
            right=l if j==0 else Bf.T@(k*v)
            a=lu.solve(right,trans='T')
            jac.append((v-Bf@a)*N)
        J={'FE':np.stack(jac)}
        ax=c[observed[2]]%3
        degenerate={2} if np.sum(c%3==ax)==1 else set()
        if degenerate:
            assert abs(F[0,ax::3].sum()+T[observed[2]])/abs(T[observed[2]])<1e-9
            assert norm(J['FE'][2])<1e-8*abs(T[observed[2]])
        G=b.graph(x);L=b.features(x,F)
        beta=pt.zeros(len(k),requires_grad=True);pr=field(x,F,G,W,beta)
        saved[t+'_members']=np.asarray(ids['member_ids'],int)
        for s in seeds:
            line=b.prediction(x,G,F,W[s],features0=L)
            deriv=[]
            for j,val in enumerate(pr[s]):
                diff=rel(val.detach().numpy(),line[j][0],floors[j])
                checks.append(dict(tag=t,seed=s,q=Q[j],forward=diff))
                assert diff<1e-11
                deriv.append(pt.autograd.grad(val[observed[j]],beta,retain_graph=True)[0].numpy())
            J[s]=np.stack(deriv)
        for key,G0 in J.items():
            saved[t+'_'+str(key)]=G0
            for j,q in enumerate(Q):
                grad=G0[j];y=J['FE'][j]
                ref=-target(fe)[0] if j==0 else 0
                if key=='FE':
                    uerr=abs(grad.sum()-ref)/(abs(target(fe)[j]) if j in degenerate else norm(grad))
                    uniform.append(dict(tag=t,q=q,error=uerr,zero=int(j in degenerate),FE_ratio=norm(grad)/abs(target(fe)[j])))
                    assert uerr<1e-8,(t,q,uerr,norm(grad),target(fe)[j])
                    continue
                if j in degenerate:
                    stats.append(dict(tag=t,family=row['family'],scale=row['scale'],bars=len(k),seed=key,channel=q,zero=1,
                         uniform_delta=grad.sum(),uniform_FE=ref,FE_norm=norm(y),net_norm=norm(grad),net_to_peak=norm(grad)/abs(target(fe)[j])))
                    continue
                assert norm(y)>1e-8*abs(target(fe)[j])
                top=lambda z:np.argsort(-abs(z),kind='stable')[:10]
                t1,t2=top(y),top(grad)
                overlap=len(set(t1)&set(t2));near=abs(y)>=abs(y[t1[-1]])*(1-1e-8)
                stats.append(dict(tag=t,family=row['family'],scale=row['scale'],bars=len(k),seed=key,channel=q,
                    zero=0,net_to_peak=norm(grad)/abs(target(fe)[j]),rel=rel(grad,y),cos=(y@grad)/(norm(y)*norm(grad)),ratio=norm(grad)/norm(y),
                    negative=int(grad@y<0),intersect10=overlap,with_ties=int(near[t2].sum()),tie_cap=int(near.sum()),
                    uniform_delta=grad.sum(),uniform_FE=ref,FE_norm=norm(y),net_norm=norm(grad)))
        def original(dv):
            a=dict(x,area_m2=x['area_m2']*(1+dv))
            k1=a['E_Pa']*a['area_m2']/a['length_m'];G1=b.graph(a);L1=b.features(a,F)
            u1=linear(Bf.T@Bf.multiply(k1[:,None])).solve(F[0,f])
            v1=k1*(Bf@u1)
            out={'FE':target([u1,v1,Bc.T@v1-F[0,c]])}
            for s in W:out[s]=target([h[0] for h in b.prediction(a,G1,F,W[s],features0=L1)])
            return out
        sw=np.zeros_like(k);sw[:2]=[1,-1]
        directions=dict(swap=sw,uniform=np.ones_like(k),random=rng.choice([-1.,1.],size=len(k)))
        for label,d in directions.items():
            for eps in (1e-3,5e-4,1e-4):
                plus,minus=original(eps*d),original(-eps*d)
                for key,g in J.items():
                    difference=(plus[key]-minus[key])/(2*eps)
                    for j,q in enumerate(Q):
                        ana=g[j]@d;delta=abs(difference[j]-ana)
                        fd.append(dict(tag=t,method=str(key),q=q,direction=label,step=eps,analytical=ana,
                            numerical=difference[j],absolute=delta,zero=int(j in degenerate and key=='FE'),normalized=delta/(abs(target(fe)[j]) if j in degenerate and key=='FE' else norm(g[j]))))
        print(t,len(k),flush=True)
    print('forward',max(x['forward'] for x in checks),'uniform',max(x['error'] for x in uniform))
    for m in ('FE','NN'):
        print(m,[max(d['normalized'] for d in fd if (d['method']=='FE')==(m=='FE') and d['step']==e) for e in (1e-3,5e-4,1e-4)])
    assert len(stats)==81 and len(fd)==972 and max(d['normalized'] for d in fd if d['step']==1e-4)<1e-6
    output=R/'dev'
    for lab,rows in [('summary',stats),('coordinates',gradient_index),('forward',checks),('uniform',uniform),('fd',fd)]:
        table(output/('grad_'+lab+'.csv'),rows)
    pack(output/'grad_all.npz',**saved)
if __name__=='__main__':main()
