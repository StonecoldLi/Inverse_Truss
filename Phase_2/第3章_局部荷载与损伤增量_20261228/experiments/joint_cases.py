"""Controlled changes to the shape of the force and four prescribed stiffnesses."""
from bridge import *
from joint_load import JointResponse,condensed,unit_loads,rows as member_rows
from graph_filter import cycles
from bounded import prepare

base=[g for g in BR if int(g[1:])<100]
def design(g,x):
    f=x['free'];rng=np.random.default_rng(42600+int(g[1:]))
    n=32;ids=x['rank_R'];pts=x['xyz_m']
    assert len(ids)>=32 and len(set(ids))==len(ids)
    for p,kind in [(1,'point'),(2,'pair'),(8,'patch'),(32,'scattered')]:
        idx=np.array([rng.choice(12,4,replace=False) for _ in range(n)])
        loss=rng.uniform(.0001,.25,(n,4))
        coeff=np.column_stack([np.ones(n),rng.uniform(-1,1,n)])
        nodes=np.array([rng.choice(ids,p,replace=False) for _ in range(n)])
        forces=rng.normal(size=(n,p,3))
        if p==2:
            forces[:,:,:2]=0.;forces[:,:,2]=[1.,-1.]
        if p==8:
            for j,selected in enumerate(nodes[:,0].copy()):
                length=norm(pts[ids]-pts[selected],axis=1)
                use=np.argsort(length,kind='stable')[:8];nodes[j]=ids[use]
                taper=1./(1.+length[use]/max(length[use].mean(),1.e-12))
                forces[j]=taper[:,None]*[.45,.15,-1.]
        forces*=1000./norm(forces,axis=2).sum(axis=1)[:,None,None]
        assert abs(norm(forces,axis=2).sum(axis=1)-1000.).max()<1e-10
        for mode in ('pure','M','G'):
            yield kind,mode,(nodes,forces,idx,loss,coeff if mode!='pure' else None, np.ones(n) if mode=='G' else None)

def reference(x,F,sy,I,S,q):
    b,c,k,K,lu=sy
    nodes,P,idx,d,a,w=q
    z=np.zeros((len(nodes),x['xyz_m'].size))
    z.reshape(len(z),-1,3)[np.arange(len(z))[:,None],nodes]=P
    if a is not None:z+=a@F
    u=lu.solve(np.asfortranarray(z[:,x['free']].T)).T
    N=(b@u.T).T*k
    before=u[:,S];change=np.empty_like(before);after=np.empty_like(before)
    grad=np.zeros((len(nodes),len(S),len(I)));bb=b[I].toarray()
    opt=np.zeros((x['xyz_m'].size,len(I)))
    for col,bar in enumerate(I):
        opt[3*x['connectivity'][bar]+2,col]=.5*7850.*x['area_m2'][bar]*x['length_m'][bar]*9.81
    for j,(sel,val) in enumerate(zip(idx,d)):
        J=I[sel]
        f=z[j:j+1];y=(u[j:j+1],N[j:j+1])
        DF=None if w is None else w[j]*source(x,J,val)[None,:]
        v,t,ds=refactor_change(x,f,b,c,k,y,J,val,DF)
        change[j]=v[0][0,S];after[j]=t[0][0,S]
        rhs=bb.T*((bb@t[0][0])*k[I])[None,:]
        if w is not None:rhs+=w[j]*opt[x['free']]
        grad[j]=ds[2].solve(np.asfortranarray(rhs))[S]
    return before,change,after,grad

def projection(sy,W,trial):
    """Energy-orthogonal projection. W is a bank of right-hand sides, not solve results."""
    b,c,k,K,lu=sy
    T=np.sqrt(k)[:,None]*(b@trial)
    sizes=norm(T,axis=0);valid=sizes>0
    V=trial[:,valid]/sizes[valid]
    left,s,rt=la.svd(T[:,valid]/sizes[valid],full_matrices=False)
    rank=int((s>s[0]*max(T.shape)*np.finfo(s.dtype).eps).sum())
    Q=V@(rt[:rank].T/s[:rank])
    er=float(abs(Q.T@(K@Q)-np.eye(rank)).max())
    if er>1.e-7:raise ValueError('Invalid energy projection')
    return Q@(Q.T@W),rank,er

def candidates(g,x,I,S,sy,nets):
    from graphnet import predict
    b,c,k,K,lu=sy
    J=unit_loads(len(x['free']),S)
    A=member_rows(b,k,I).T.toarray()
    W=np.column_stack([J,A]);Z=lu.solve(J)
    aux=np.random.default_rng(62100+int(g[1:])).choice(np.setdiff1d(np.arange(len(k)),I),len(I),replace=False)
    other=member_rows(b,k,aux).T.toarray()
    yield 'direct',0,None,W.shape[1],0.
    def act(tag,seed,U):
        ans,rank,er=projection(sy,W,np.column_stack([Z,U]))
        return tag,seed,ans,rank,er
    yield act('stations',0,Z[:,:0])
    yield act('other',0,lu.solve(other))
    yield act('aligned',0,lu.solve(A))
    F=np.zeros((len(I),x['xyz_m'].size));F[:,x['free']]=A.T
    for seed,net in nets.items():yield act('network',seed,predict(net,x,F)[0].T)
    cfg=jread(RES/'bounded/bounded.json')
    op,details=prepare(x,cfg['cut'],True,sy[:4])
    for n,y in cycles(op,F,cfg['weights'],(1,2,4)):
        yield act('band'+str(n),0,y[0].T)

def check_entries(designs,y,out,g):
    case=[];points=[];selected=members(y,g)[0]
    for kind,mode,args in designs:
        nodes,P,idx,d,c,w=args
        for j in range(len(nodes)):
            row=dict(g=g,kind=kind,mode=mode,row=j+1)
            if mode=='pure':
                for n,f in zip(nodes[j],P[j]):
                    points.append(dict(g=g,kind=kind,row=j+1,node=int(y['node_ids'][n]),Fx=f[0],Fy=f[1],Fz=f[2]))
            case.append(dict(**row,bar=' '.join(map(str,y['member_ids'][selected[idx[j]]])),loss=' '.join(map(str,d[j])),
                  c06=0 if c is None else c[j,0],wx=0 if c is None else c[j,1]))
    table(out/'forces'/(g+'.csv'),points);table(out/'choices'/(g+'.csv'),case)

def all_columns(g,x,I,S,sy,nets):
    from output_space import right,projected,full_force,correct
    from graphnet import predict
    from core import system
    # Independently assemble nominal equations. No FE solve is made with these directions.
    sy=system(x)
    W=right(sy,I,S)
    cfg=jread(RES/'bounded/bounded.json')
    op,h=prepare(x,cfg['cut'],True,sy)
    def act(tag,seed,U):
        ans,rank,er=projected(sy,W,U)
        return tag,seed,ans,rank,er
    for key,short in [('weights','trained'),('standard','fixed')]:
        for n,Y in correct(x,op,W,cfg[key],(1,2,4)):
            yield act(short+str(n),0,Y)
    for n,Y in correct(x,op,W,cfg['weights'],(1,2),.5*(op.J@(op.JT@W))):
        yield act('block'+str(n),0,Y)
    for seed,net in nets.items():
        y=predict(net,x,full_force(x,W))[0].T
        yield act('network',seed,y)
        for n,Y in correct(x,op,W,cfg['weights'],(1,2),y):
            yield act('warm'+str(n),seed,Y)

def run(out,which,replace_all=False):
    assert_fresh(out);net={s:weights('gnn',s) for s in SEEDS}
    start=clock();head=[];fail=[]
    for g in which:
        assert g in base
        x=bridge(g);F=x['F'];assert list(x['keys'])==['C06','WX']
        I=members(x,g)[0];S=stations(x,g,35,'Z')[:8]
        assert len(I)==12 and len(S)==8
        Y,sy=exact(x,F,True)
        designs=list(design(g,x))
        if not replace_all:check_entries(designs,x,out,g)
        else:(out/'delta').mkdir(parents=True,exist_ok=True)
        reference_values=[reference(x,F,sy,I,S,q) for k,m,q in designs]
        observations=[];tested=0;archive={}
        if replace_all:
            exact_rows=JointResponse(x,sy,I,S,F,WEIGHT)
            archive['direct_0']=np.vstack([exact_rows.batch(*p)[1] for k,v,p in designs])
        maker=all_columns if replace_all else candidates
        for arm,seed,col,rank,er in maker(g,x,I,S,sy,net):
            tested+=1
            meta=dict(**context(g),arm=arm,seed=seed)
            try:
                lib=JointResponse(x,(*sy[:4],None) if replace_all else sy,I,S,F,WEIGHT,columns=col)
                increments=[]
                head.append(dict(**meta,rank=rank,ortho=er,bytes=lib.bytes(),
                    spread=max(np.linalg.eigvalsh(lib.G)),members=' '.join(map(str,x['member_ids'][I])),
                    nodes=' '.join(map(str,x['node_ids'][x['free'][S]//3]))))
                for (kind,mode,p),truth in zip(designs,reference_values):
                    y=lib.batch(*p,jacobian=True)
                    if replace_all:increments.append(y[1])
                    before,delta,after,jac=truth
                    err=[abs(v-t).max(axis=1) for v,t in zip(y[:3],truth[:3])]
                    eJ=norm(y[3]-jac,axis=1);sJ=norm(jac,axis=1)
                    Jactive=sJ*1.e-4>np.maximum(1.e-12,norm(before,axis=1)*1.e-9)[:,None]
                    jacerr=abs(y[3]-jac).max((1,2))
                    size=norm(delta,axis=1);gap=norm(y[1]-delta,axis=1)
                    active=size>np.maximum(1.e-12,norm(before,axis=1)*1.e-9)
                    for j in range(len(size)):
                        observations.append(dict(**meta,kind=kind,mode=mode,row=j+1,
                           initial_um=norm(before[j])*1e6,actual_um=size[j]*1e6,predicted_um=norm(y[1][j])*1.e6,
                           initial_error_um=err[0][j]*1e6,delta_error_um=err[1][j]*1e6,total_error_um=err[2][j]*1e6,
                           Jac_abs_m=jacerr[j],Jac_lin_um=jacerr[j]*100.,Jac_accept_abs=int(jacerr[j]*100.<=.01),
                           Jac_rel=norm(eJ[j])/norm(sJ[j]) if norm(sJ[j])>0. else None,
                           Jac_active=int(sum(Jactive[j])),Jac_pass=int(sum(Jactive[j]&(eJ[j]<=.02*sJ[j]))),
                           Jac_weak_max_m=max(eJ[j][~Jactive[j]],default=0.),
                           active=int(active[j]),rel=gap[j]/size[j] if size[j]>0 else None,
                           accept_abs=int(err[1][j]<=1.e-8),accept_rel=int(gap[j]<=.02*size[j]) if active[j] else ''))
                if replace_all:archive[arm+'_'+str(seed)]=np.vstack(increments)
            except (ValueError,np.linalg.LinAlgError) as ex:
                fail.append(dict(**meta,error=str(ex)))
        assert tested==(17 if replace_all else 10)
        if replace_all:np.savez_compressed(out/'delta'/(g+'.npz'),**archive)
        table(out/'scores'/(g+'.csv'),observations)
        print(g,len(observations),len(fail),round(clock()-start,2),flush=True)
    table(out/'models.csv',head);dump(out/'failures.json',fail)
    provenance(out/'environment.json',[__file__,ENGINE/'joint_load.py',RES/'bounded/bounded.json'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path);cli.add_argument('--models',nargs='+')
    cli.add_argument('--all-columns',action='store_true')
    a=cli.parse_args();run(a.out,a.models or base,a.all_columns)

