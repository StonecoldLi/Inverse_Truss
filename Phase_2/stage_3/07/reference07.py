"""Independent reference route. Verify all prediction ledgers before reading development targets or solving."""
from common07 import *
import setup02 as o
import reference as ref
def verify(D):
    lock=js(D/'locked.json')
    assert lock['models']==sha(R/'models.csv') and lock['failures']==0
    assert all(sha(D/key)==v for key,v in lock['files'].items())
    records=read(D/'prediction_files.csv')
    assert len(records)==48*len(book(D.name))
    assert all(sha(D/'predictions'/r['tag']/(r['id']+'.npz'))==r['sha'] for r in records)
    for j,n in lock['counts'].items():
        if not n:continue
        a=read(D/(j+'_predictions.csv'))
        assert len(a)==len({(r['tag'],r['key'],r['arm'],r['seed'],r['mode']) for r in a})==54*n
        assert all(r['valid']=='1' for r in a)
def one(D,r):
    t=r['tag'];keys=r['keys'].split();x=inputs(D,r);F=x.pop('F')
    if D.name=='test' and r['role']=='main':
        a=js(D/'geometry'/t/'accepted.json')
        o.records[t]=a;o.ledger[t]=a
    x.update(H__E=x['E_Pa'],H__A=x['area_m2'])
    B,K,H,LU,k,status=ref.model(t,x)
    free,fixed=x['free'],x['fixed']
    def solve(G):
        U=np.zeros_like(G);U[:,free]=LU.solve(np.asfortranarray(G[:,free].T)).T
        N=(B@U.T).T*k
        return [U[:,free],N,(B[:,fixed].T@N.T).T-G[:,fixed]]
    # single factorization. Each direct RHS also serves to check the reconstruction
    direct=solve(F);Y=[z.copy() for z in direct]
    if r['role']=='main':
        base=load(D/'forces'/(t+'.npz'))['base'] if D.name=='test' else load(S/'02/work'/t/'forces.npz')['reference'][:8]
        assert rel(o.M@base,F[:30])<1e-12
        W=np.vstack([o.M,np.eye(8)[[0]*4]+(.55 if D.name=='test' else .52)*np.eye(8)[2:6]])
        assert rel(W@base,F[:34])<1e-12
        for i,z in enumerate(solve(base)):Y[i][:34]=W@z
    n=len(F);p=x['xyz_m'];U=np.zeros_like(F);U[:,free]=Y[0]
    a,b=x['connectivity'].T;v=p[b]-p[a];length=norm(v,axis=1);d=v/length[:,None]
    u=U.reshape(n,-1,3);N=np.sum((u[:,b]-u[:,a])*v,2)*(x['E_Pa']*x['area_m2']/length**2)
    end=N[:,:,None]*d
    internal=np.zeros((len(p),n,3))
    np.add.at(internal,a,-end.transpose(1,0,2));np.add.at(internal,b,end.transpose(1,0,2))
    res=internal.transpose(1,0,2).reshape(F.shape)-F
    ext=F.copy();ext[:,fixed]+=Y[2];ext=ext.reshape(n,-1,3)
    y0=None
    if D.name=='dev':
        from view02 import View
        y0=View('dev').targets(t)
    # Second stiffness assembly by 3-by-3 blocks; includes distributed and corner loads.
    ii=[5,30,34,38,42,45,46,49] if n==54 else list(range(n))
    H2,alt=ref.independent(t,x,F[ii],{q:z[ii] for q,z in zip(Q,Y)})
    eK=ref.snorm(K-H2)/ref.snorm(K)
    status.update(alt,K_independent=eK,tag=t,role=r['role'],direct_rhs=n,base_rhs=8 if n==54 else 0,factors=1)
    assert eK<1e-12
    rows=[]
    for j,key in enumerate(keys):
        scale=norm(F[j].reshape(-1,3),axis=1).sum()
        err=dict(free=norm(res[j,free])/norm(F[j,free]),end_N=rel(N[j],Y[1][j],1e-6),end_R=rel(res[j,fixed],Y[2][j],1.),
                 force=norm(ext[j].sum(0))/scale,moment=norm(np.cross(p,ext[j]).sum(0))/(scale*np.ptp(p,axis=0).max()))
        for q,z,vec,f in zip(Q,Y,direct,floors):
            err['direct_'+q]=rel(z[j],vec[j],f)
            if y0 is not None:err['existing_'+q]=rel(z[j],y0[q][j],f)
        assert max(err.values())<1e-10,(t,key,err)
        rows.append(dict(tag=t,key=key,role=r['role'],route='linear combination' if n==54 and j<34 else 'direct',**err))
    dest=D/'references'/(t+'.npz');pack(dest,**dict(zip(Q,Y)));status['y_sha']=sha(dest)
    return rows,status
def main(d):
    D=stage(d);assert not (D/'ref_pass.json').exists()
    verify(D)
    rows=[];g=[]
    for i,r in enumerate(book(d)):
        a,z=one(D,r);rows+=a;g.append(z)
        if not i%10:print(i,r['tag'],flush=True)
    assert len(rows)==(1620 if d=='dev' else 3276)
    table(D/'reference_checks.csv',rows);table(D/'stability.csv',g)
    dump(D/'ref_pass.json',dict(locked=sha(D/'locked.json'),checked=len(rows),stability=sha(D/'stability.csv'),
          checks=sha(D/'reference_checks.csv'),completed=time.time()))
if __name__=='__main__':main(sys.argv[1])
