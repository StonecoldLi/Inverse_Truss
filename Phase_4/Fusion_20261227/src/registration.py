"""Observation rank with unknown rigid transforms and per-load nuisance scale.
All poses are infinitesimal perturbations, not a registration of the observed site.
"""
from equivalence import *
from itertools import combinations
from patch_model import Model,calibrate,evidence,logsumexp
def pose(x):
    a,b,c=x;return np.c_[np.eye(3),np.array([[0,c,-b],[-c,0,a],[b,-a,0]])]
def obs(z,choice,axes,ref):
    # Coordinates centred once for the 7-node patch. Translation in um, rotation in urad.
    nodes=np.array(choice)
    rows=(3*nodes[:,None]+np.array([2]if axes=='Z'else[0,1,2])[None,:]).ravel()
    C=np.vstack([pose(x)for x in z['xyz']-z['xyz'].mean(axis=0)])[rows]
    raw=z['D'][:,rows,:2]*1e6
    modes=[];blocks=[];scale=[];ranks=[]
    for l in [0,1]:
        u=z['u'][rows,l]*1e6
        A=C[:,:0]if ref=='external'else C if ref=='internal'else np.c_[C,u]
        if A.size:
            den=np.maximum(np.linalg.norm(A,axis=0),1.e-20)
            U,s,v=np.linalg.svd(A/den,full_matrices=True)
            rank=int(np.count_nonzero(s>1.e-9*max(s)))
            P=U[:,rank:]
            assert np.linalg.norm(P.T@A)/max(np.linalg.norm(A),1)<1e-8
        else:rank=0;P=np.eye(len(u))
        blocks.append(raw[:,:,l]@P);ranks.append(rank);scale.append(u)
        modes.append(P)
    Y=np.column_stack(blocks)
    return dict(rows=rows,Q=modes,G=C,T=Y,U=scale,n=len(rows),rank=ranks)
def project(q,vals):
    return np.concatenate([v@M for v,M in zip(vals,q['Q'])],axis=-1)
def oracle(q,z,sd):
    # Known j and d vs a zero mean. Average the optimal one-sided power at false alarm .05.
    sigma=sd*np.sqrt(2.)
    s=np.linalg.norm(q['T'],axis=1)/sigma
    x,w=np.polynomial.legendre.leggauss(32);d=.175+.075*x
    p=ndtr((s[:,None]*d)/(1.-z['rho'][:,None]*d)-ndtri(.95))
    return float(np.mean((p@w)/2)),float(np.min((p@w)/2))
def scores(model,y,first=False):
    b=y@model.T.T
    s,proj,rho=np.broadcast_arrays(model.s,b,model.rho)
    loge=evidence('B',s.ravel(),proj.ravel(),rho.ravel(),return_moments=False)[0].reshape(b.shape)
    w=loge+model.log_prior
    order=np.argsort(-w,axis=1,kind='stable')
    sorted_scores=np.take_along_axis(w,order,axis=1)
    z=logsumexp(sorted_scores[:,:3],axis=1)
    # Phase 3 removes ties crossing the third-place boundary.
    close=abs(np.diff(sorted_scores[:,:4],axis=1))<=1.e-12
    allow=np.ones((len(y),3),bool)
    for t in (2,1,0):allow[:,t]=~np.all(close[:,t:],axis=1)
    cand=np.where(allow,order[:,:3],-1)
    if first:
        for u in range(5):
            ans=model.score(y[u],return_moments=False)
            assert abs(ans['score']-z[u])<1e-6
            assert [i+1 for i in cand[u]if i>=0]==ans['pre']
    return z,cand
def trial(z,choice,axes,ref,sd):
    q=obs(z,choice,axes,ref);n=q['n'];p=q['T'].shape[1];cv=sd*np.sqrt(2.)
    stamp=dict(soft=z['soft'],axes=axes,reference=ref,sd=sd,sites='|'.join(str(SITES[t]) for t in choice),n_nodes=len(choice),readings=4*n,dim=p)
    upper,worst=oracle(q,z,sd)
    if not p:return dict(**stamp,ideal=upper,ideal_lowest=worst,tau='',nH=10000,fa=0.,drift=0.,drift_and_load=0.,n=3300,hit=0.,top1=0.)
    a=Model(q['T']/cv,z['rho'],z['roles'])
    tag=int(sd*4)
    def gen(t):return np.random.default_rng([20261227,861,tag,t])
    def iid(count,seed):
        return project(q,gen(seed).standard_normal((2,count,21))[:,:,q['rows']])
    cal=iid(12000,1)
    tau=calibrate(scores(a,cal,True)[0],.04)['tau']
    h=iid(10000,2)
    move=gen(3).standard_normal((2,10000,6))*np.array([100.]*3+[10.]*3)
    bias=move@q['G'].T
    load=gen(4).standard_normal((2,10000,1))*.005*np.stack(q['U'])[:,None,:]
    b1=project(q,bias)/cv;b2=project(q,load)/cv
    if ref!='external':assert np.max(abs(b1))<1e-5 and (ref=='internal'or np.max(abs(b2))<1.e-7)
    rates=[np.mean(scores(a,y)[0]>tau)for y in (h,h+b1,h+b1+b2)]
    j=np.tile(np.arange(11),300);d=gen(5).uniform(.10,.25,len(j))
    y=iid(len(j),6)+a.T[j]*(d/(1-z['rho'][j]*d))[:,None]
    val,top=scores(a,y,True)
    # For a unique top label require the evidence of the first two not to tie.
    score_y=y@a.T.T
    s0,b,r0=np.broadcast_arrays(a.s,score_y,a.rho)
    logw=evidence('B',s0.ravel(),b.ravel(),r0.ravel(),return_moments=False)[0].reshape(b.shape)+a.log_prior
    unique=np.diff(np.sort(logw,axis=1)[:,-2:],axis=1)[:,0]>1.e-12
    return dict(**stamp,ideal=upper,ideal_lowest=worst,tau=tau,nH=len(h),fa=rates[0],drift=rates[1],drift_and_load=rates[2],n=len(j),
        hit=np.mean((val>tau)&(top==j[:,None]).any(1)),top1=np.mean((val>tau)&(top[:,0]==j)&unique))
def main():
    records=[];selections=[];trials=[]
    for soft in [0,1]:
        z=model(soft)
        for axes in ['Z','XYZ']:
            for ref in ['external','internal','internal_scale']:
                for count in range(1,8):
                    opts=list(combinations(range(7),count))
                    matrix=[obs(z,c,axes,ref) for c in opts]
                    for sd in [1.25,10.,100.,1000.]:
                        evaluations=[]
                        for opt,q in zip(opts,matrix):
                            val,low=oracle(q,z,sd)
                            rec=dict(soft=soft,axes=axes,reference=ref,sd=sd,sites='|'.join(str(SITES[t])for t in opt),
                                n_nodes=count,readings=q['n']*4,dim=q['T'].shape[1],rank1=q['rank'][0],rank2=q['rank'][1],ideal=val,ideal_lowest=low)
                            records.append(rec);evaluations.append(rec)
                        vals=[q['ideal']for q in evaluations]
                        ix=int(np.argmax(vals));opt=opts[ix]
                        selections.append(dict(**evaluations[ix],n_comb=len(opts),median=np.median(vals),smallest=min(vals)))
                        if sd in [1.25,10.] and count in ([3,4,6,7]if axes=='Z'else [2,3,4,7]):
                            t=trial(z,opt,axes,ref,sd)
                            trials.append(t)
                            if sd==1.25 and count in ([6,7] if axes=='Z'else [2,7]):
                                print(soft,axes,count,ref,*(round(float(t[k]),5)for k in ['dim','ideal','fa','hit','drift','drift_and_load']),flush=True)
    save('pose_design.csv',records);save('pose_best.csv',selections);save('pose_trials.csv',trials)
if __name__=='__main__':main()
