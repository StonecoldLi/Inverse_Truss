"""Optional single-horizontal-restraint nuisance removal on paired node displacements.
The detector is trained only by a separate healthy calibration. Do not mix with raw cuts.
"""
from inverse import *
from scipy.sparse import csr_matrix
def orth(X):
    n=np.linalg.norm(X,axis=0)
    a,b,_=np.linalg.svd(X/np.maximum(1.e-13,n),full_matrices=False)
    return a[:,b>max(1.e-10*b.max(),1e-12)]
def project(X,Q):
    return X-(X@Q)@Q.T
def modes(s,rows):
    keys=mask(rows);check(all(k[1]=='node' for k in keys),'adaptive mode requires nodal translations')
    loads=list(dict.fromkeys(k[0] for k in keys));check(len(loads)==2,'exactly two load cases')
    ids=np.array([loads.index(k[0]) for k in keys])
    ix=np.searchsorted(s.free,[3*(k[2]-1)+'XYZ'.index(k[3]) for k in keys])
    sd=np.array([k[5]*1.e-6*math.sqrt(2) for k in keys])
    f=np.array([s.F[l] for l in loads]).T
    ut=s.lu.solve(f);wl=np.eye(2)[ids]/sd[:,None]
    sigma=np.array([np.ones(len(s.c)),np.select([s.role=='upper_chord',s.role=='lower_chord'],[1.,-1.],0.)])
    temp=s.lu.solve(s.B.T@(s.k[:,None]*s.L[:,None]*1.2e-5*sigma.T))
    Q0=orth(np.c_[ut[ix]*wl,temp[ix]/sd[:,None]])
    fixed=np.setdiff1d(np.arange(s.x.size),s.free);fixed=fixed[fixed%3!=2]
    check(len(fixed)>0,'no horizontal restraints')
    e=(s.x[s.c[:,1]]-s.x[s.c[:,0]])/s.L[:,None]
    B=csr_matrix((np.c_[-e,e].ravel(),(3*s.c[:,:,None]+np.arange(3)).ravel(),np.arange(len(e)+1)*6),shape=(len(e),s.x.size))
    V=-s.lu.solve((s.B.T@diags(s.k)@B[:,fixed]).toarray())
    h=np.zeros((len(fixed),len(rows),2))
    for j in range(len(fixed)):
        A=V[ix,j,None]*wl;C=A-Q0@(Q0.T@A)
        q=orth(C)
        h[j,:,:q.shape[1]]=q
    return Q0,h,fixed
def choices(Y,h):
    # Rank <= 2 and a Bonferroni bound for the healthy no-shift case.
    z=(Y@h.transpose((1,0,2)).reshape(Y.shape[1],-1)).reshape(len(Y),len(h),2)
    energy=(z*z).sum(2);q=energy.argmax(1)
    maximum=energy.max(1);threshold=2*np.log(len(h)/.005)
    # Do not split numerically indistinguishable directions for an alteration diagnosis.
    return np.where(maximum>threshold,q,-1),maximum,float(threshold)
def shape(s,rows):
    arch,y=s.channels(rows);q,h,fixed=modes(s,rows)
    T=project(arch.T,q)
    return arch,y,T,q,h,fixed
def robust(s,model,rows,cal):
    check(cal.get('method')=='one_horizontal_adaptive','require an adaptive calibration')
    arch,y,T,q,h,fixed=shape(s,rows)
    j,z,t=choices(y[None],h);u=int(j[0])
    if u>=0:T=project(T,h[u])
    # For a fixed chosen subspace, T' y = (P T)' y, and scoring uses the projected norm.
    class Case:
        def channels(self,unused):return Model(T,s.rho,s.role),y
        def __getattr__(self,k):return getattr(s,k)
    out=infer(Case(),model,rows,cal,supplement=False,method='one_horizontal_adaptive')
    out['nuisance']=dict(score=z[0],threshold=t,base_rank=q.shape[1],candidate_axes=len(fixed),projected_node1=(int(fixed[u]//3+1) if u>=0 else None),axis=('XYZ'[fixed[u]%3] if u>=0 else None),meaning='nuisance subspace only, not a bearing diagnosis')
    out['next_tests']=[]
    out['note']='Post-selection estimates and intervals are conditional working values. Check all load and support records. No automatic update in this optional mode.'
    out['provisional_member1']=out['write_member1'];out['provisional_d']=out['d_write']
    out['write_member1']=None;out['d_write']=0.;out['decision']='inspect' if out['alarm'] else 'retain'
    return out
def calibrate_support(s,model,rows,n,seed):
    arch,y,T,q,h,fixed=shape(s,rows);rg=np.random.default_rng(seed)
    z=rg.standard_normal((n,len(rows)));j,_,_=choices(z,h);scores=np.zeros(n)
    for k in np.unique(j):
        b=Model(T if k<0 else project(T,h[k]),s.rho,s.role)
        for i in np.flatnonzero(j==k):scores[i]=b.score(z[i],return_moments=False)['score']
    return dict(fingerprint=fingerprint(model,rows),method='one_horizontal_adaptive',alarm=calibrate(scores,.04)['tau'],strict=calibrate(scores,.005)['tau'],n=n,seed=seed,scope='one specified structure and mask, independent Gaussian null pairs')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['infer','calibrate']);p.add_argument('folder',type=Path);p.add_argument('--out',type=Path);p.add_argument('--n',type=int,default=10000);p.add_argument('--seed',type=int,default=72603)
    a=p.parse_args();r=a.folder;m=read(r/'model.json');s=Structure(m);rows=csv_in(r/'readings.csv')
    check(a.n>=200,'at least 200')
    res=calibrate_support(s,m,rows,a.n,a.seed) if a.command=='calibrate' else robust(s,m,rows,read(r/'calibration_adaptive.json'))
    if a.out:save(a.out,res)
    else:print(json.dumps(res,ensure_ascii=False,indent=2,default=lambda q:q.tolist()))


