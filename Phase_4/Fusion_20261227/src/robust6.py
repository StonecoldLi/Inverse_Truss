"""Same 24 paired readings, two possible supports. Exhaust all 54,264 channel sets."""
from registration import *
def info(z,raw):
    # Two load directions. Rows are physical candidate members.
    # Hypothetical zero-mean independent coefficient prior for the D criterion only.
    nodes,weights=np.polynomial.legendre.leggauss(32)
    d=.175+.075*nodes
    c=d/(1.-z['rho'][:,None]*d)
    T=raw.reshape(len(raw),11,12)/(1.25*np.sqrt(2))
    s=np.linalg.norm(T,axis=2)
    power=np.zeros_like(s)
    t=ndtri(.95)
    for i in range(len(weights)):power+=ndtr(s*c[None,:,i]-t)*weights[i]/2
    W=T*np.sqrt((c*c)@weights/22)[None,:,None]
    _,val=np.linalg.slogdet(np.eye(11)+(W@W.transpose(0,2,1)))
    return power.mean(1),val
def batch_space(G,indices):
    A=G[indices]
    den=np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1.e-20)
    u,s,_=np.linalg.svd(A/den,full_matrices=True)
    keep=s<=s[:,:1]*1.e-9
    P=u*keep[:,None,:]
    assert np.max(abs(P.transpose(0,2,1)@A))<1.e-6
    return P,keep.sum(1)
def designs(zs):
    allc=np.array(list(combinations(range(21),6)))
    assert len(allc)==54264
    G=np.vstack([pose(x)for x in zs[0]['xyz']-zs[0]['xyz'].mean(0)])
    assert np.array_equal(zs[0]['xyz'],zs[1]['xyz'])
    xyz=(allc[:,::3]%3==0).all(1)&(np.diff(allc.reshape(-1,2,3),axis=2)==1).all((1,2))
    vert=(allc%3==2).all(1)
    assert xyz.sum()==21 and vert.sum()==7
    plans=[];matrix={}
    for ref in ['external','internal']:
        result=[]
        for sl in np.array_split(allc,40):
            if ref=='internal':P,n=batch_space(G,sl)
            else:n=np.full(len(sl),6)
            values=[2*n]
            for z in zs:
                grid=(z['D'][:,sl,:2]*1.e6).transpose(1,0,3,2)
                if ref=='internal':grid=grid@P[:,None]
                power,det=info(z,grid)
                values.extend([power,det])
            result.append(np.column_stack(values))
        V=np.vstack(result)
        matrix[ref]=V
        f=np.minimum(V[:,1],V[:,3]);det=np.minimum(V[:,2],V[:,4])
        for name,metric in [('Z',np.where(vert,f,-np.inf)),('XYZ',np.where(xyz,f,-np.inf)),('D',det),('detection',f)]:
            ix=int(np.flatnonzero(metric>max(metric)-1.e-11)[0])
            a=allc[ix];label='|'.join(str(SITES[i//3])+'XYZ'[i%3]for i in a)
            plans.append(dict(reference=ref,policy=name,indices=a.tolist(),labels=label,n_nodes=len(set(a//3)),
                dim=int(V[ix,0]),ideal_stiff=float(V[ix,1]),ideal_soft=float(V[ix,3]),ideal_min=float(f[ix]),D_min=float(det[ix])))
    np.savez_compressed(R/'robust6_catalogue.npz',indices=allc,columns='dim ideal_stiff D_stiff ideal_soft D_soft'.split(),**matrix)
    report('robust6_frozen.json',plans)
def projectors(z,indices,mode):
    C=np.vstack([pose(x)for x in z['xyz']-z['xyz'].mean(0)])[indices]
    if mode=='internal':
        A=C/np.maximum(np.linalg.norm(C,axis=0),1e-20);u,s,_=np.linalg.svd(A)
        p=u[:,s<=s[0]*1e-9]
        assert np.linalg.norm(p.T@C)<1.e-7
    else:p=np.eye(6)
    return p
def fitted(zs,layout,sd):
    indices=layout['indices'];p=projectors(zs[0],indices,layout['reference'])
    assert p.shape[1]*2==layout['dim']>0
    a=[]
    for z in zs:
        b=z['D'][:,indices,:2].transpose(0,2,1)@p
        T=b.reshape(11,-1)*1.e6/(sd*np.sqrt(2.))
        a.append(Model(T,z['rho'],z['roles']))
    return p,a
def classify(a,y,inspect=False):
    scores=[]
    for v in a:
        s,b,rho=np.broadcast_arrays(v.s,y@v.T.T,v.rho)
        s0=evidence('B',s.ravel(),b.ravel(),rho.ravel(),return_moments=False)[0].reshape(b.shape)+v.log_prior
        scores.append(s0)
    w=np.logaddexp(*scores)-np.log(2.)
    ix=np.argsort(-w,axis=1,kind='stable');t=np.take_along_axis(w,ix[:,:4],axis=1)
    allowed=abs(np.diff(t,axis=1))>1e-12
    active=np.maximum.accumulate(allowed[:,::-1],axis=1)[:,::-1]
    top=np.where(active,ix[:,:3],-1)
    first=np.where(allowed[:,0],ix[:,0],-1);val=logsumexp(t[:,:3],axis=1)
    if inspect:
        from scorer import rank
        for j in range(6):
            ll=[m.score(y[j],return_moments=False)['logw']for m in a]
            value,pre,one,_=rank(np.logaddexp(*ll)-np.log(2.))
            assert abs(val[j]-value)<1e-7
            assert [i+1 for i in top[j] if i>=0]==pre
            assert (first[j]+1 if first[j]>=0 else None)==one
    return val,top,first
def main():
    zs=[model(s)for s in [0,1]]
    designs(zs)
    plans=json.loads((R/'robust6_frozen.json').read_text(encoding='utf8'));rows=[];tables=[]
    for sd in [1.25,10.]:
        def rand(t):return np.random.default_rng([20261227,883,int(sd*4),t])
        j=np.tile(np.arange(11),900);d=rand(1).uniform(.1,.25,len(j))
        for pl,layout in enumerate(plans):
            p,a=fitted(zs,layout,sd)
            def iid(k,t):
                y=rand(t).standard_normal((k,2,21))
                return (y[:,:,layout['indices']]@p).reshape(k,-1)
            tau=calibrate(classify(a,iid(24000,2),True)[0],.04)['tau']
            h=classify(a,iid(20000,3))[0]
            r={k:v for k,v in layout.items()if k!='indices'}
            r.update(nH=len(h),fa=float((h>tau).mean()),threshold=tau,n=len(j),sd=sd)
            for soft,z in enumerate(zs):
                y=iid(len(j),4)+a[soft].T[j]*(d/(1-z['rho'][j]*d))[:,None]
                score,top,first=classify(a,y,True)
                alarm=score>tau;hit=alarm&(top==j[:,None]).any(1)
                r['hit_'+str(soft)]=hit.mean()
                r['first_'+str(soft)]=(alarm&(first==j)).mean()
                tables.append(np.c_[np.full(len(j),sd),np.full(len(j),pl),np.full(len(j),soft),j,d,score,alarm,top,first,hit])
            r['min_hit']=min(r['hit_0'],r['hit_1'])
            rows.append(r);print(sd,layout['reference'],layout['policy'],layout['labels'],layout['dim'],*(round(r[k],4)for k in ('fa','ideal_min','hit_0','hit_1','min_hit')),flush=True)
    save('robust6_summary.csv',rows)
    np.savez_compressed(R/'robust6_trials.npz',cases=np.vstack(tables),edge_ids=zs[0]['edges'],columns='sd layout soft member_index d score alarm first_index second_index third_index leader_index hit3'.split())
if __name__=='__main__':main()
