"""Remove the response direction spanning two observed geometry hypotheses.
This is a constructed stress test, not a time-history estimate, not an in-situ load test.
"""
from patch_model import *
from scipy.stats import chi2
def proj(Q,X):return X-(X@Q[:,None])*Q[None,:]
def compare(soft,external=None,subset=None):
    rng=np.random.default_rng([20261227,812])
    m=get_model('22',soft,subset=subset);m1=get_model('23',soft,subset=subset)
    ne=len(m['edges']);ny=2*len(m['K'])
    chord=m1['xyz']-m['xyz']
    # synthetic, independent geometric perturbation in local coordinates orthogonal in shape space
    # preserve origin (4) and coordinate convention of reference axes by re-canonicalizing, where applicable.
    def off(i):
        z=np.random.default_rng([20261227,813,i]).standard_normal(chord.shape)
        x=m['xyz'];A=np.eye(3)
        rigid=np.stack([np.broadcast_to(e,x.shape) for e in A]+[np.cross(x,e) for e in A]+[chord],axis=2).reshape(-1,7)
        Q=np.linalg.qr(rigid)[0];w=z.ravel()-Q@(Q.T@z.ravel())
        return w.reshape(z.shape)*np.linalg.norm(chord)/np.linalg.norm(w)
    sd=1.25;scale=sd*np.sqrt(2)*1.e-6
    B=(m1['u']-m['u'])/scale;w=B[:,:2].ravel();q=w/np.linalg.norm(w)
    n=ne*300;idx=np.arange(n)%ne
    d=rng.uniform(.10,.25,n)
    y0=rng.standard_normal((12000,ny))
    h0=rng.standard_normal((10000,ny))
    e=rng.standard_normal((n,ny))
    res=[];props=[]
    scenarios=[('on',t,0.)for t in [0.,.25,.5,.75,1.]]+[('off'+str(i),.5,off(i)*.5) for i in range(8)]
    if external is not None:scenarios=[('epoch24',0.,external-m['xyz'])]
    for mode in ['nominal','project','paired']:
        project=mode=='project'
        trans=lambda y:proj(q,y) if project else y
        mat=m['D'][:,:,:2].reshape(ne,-1)/scale
        a=Model(trans(mat),m['rho'],m['roles'])
        s=calc(a,trans(y0),True)[0]
        tau=calibrate(s,.04)['tau'];up=calibrate(s,.005)['tau']
        if project:
            for j,x in enumerate(mat):
                props.append(dict(soft=int(soft),edge=m['edges'][j],retain=np.linalg.norm(a.T[j])/np.linalg.norm(x),cos=abs(q@x)/np.linalg.norm(x),original_snr=np.linalg.norm(x)*.2/(1-.2*m['rho'][j])))
        for name,t,pert in scenarios:
            # frozen forces in reference frame. Interpolate geometries, not displacements.
            b=get_model('23',soft,m['xyz']+t*chord+pert,subset=subset)
            w0=(b['u'][:,:2]-m['u'][:,:2]).ravel()/scale
            drift=w0 if mode!='paired' else w0*0
            null,leaders,levels=calc(a,trans(h0+drift))
            # Exploratory post-fit consistency check, no threshold changes by geometry.
            def outside(y,ids,amp,scores):
                ix=ids[:,0];coef=(scores>up)*amp/(1-amp*m['rho'][ix])
                left=trans(y)-coef[:,None]*a.T[ix]
                return (left**2).sum(1)>chi2.ppf(.99,ny-int(project))
            rejectH=outside(h0+drift,leaders,levels,null)
            c=d/(1-b['rho'][idx]*d)
            change=c[:,None,None]*b['D'][idx]
            Y=change[:,:,:2].reshape(n,-1)/scale+e+drift
            score,top,est=calc(a,trans(Y))
            reject=outside(Y,top,est,score)
            h3=(top==idx[:,None]).any(1)&(score>tau)
            leader=top[:,0];write=score>up;ok=write&(leader==idx)
            chat=write*est/(1-est*m['rho'][leader])
            # estimate geometry after damage inference. This coefficient is not an epoch/load parameter.
            t_est=((Y-chat[:,None]*mat[leader])@q)/np.linalg.norm(w) if project else np.zeros(n)
            t_est=np.clip(t_est,0.,1.)
            true=b['u'][:,2]+change[:,:,2]
            after=m['u'][:,2]+chat[:,None]*m['D'][leader,:,2]+t_est[:,None]*B[:,2]*scale
            rms=lambda x:np.linalg.norm(x,axis=1)/np.sqrt(x.shape[1])*1e6
            res.append(dict(soft=int(soft),mode=mode,geometry=name,t=t,nH=len(h0),n=n,sd=sd,raw_norm=np.linalg.norm(w0),unmodeled_norm=np.linalg.norm(trans(drift)),FA=(null>tau).mean(),H_write=(null>up).mean(),H_filtered_write=((null>up)&~rejectH).mean(),H_reject=rejectH.mean(),filtered_good=(ok&~reject).mean(),filtered_wrong=(write&~ok&~reject).mean(),rejected=reject.mean(),hit3=h3.mean(),correct_write=ok.mean(),wrong_write=(write&~ok).mean(),no_write=(~write).mean(),t_mae=np.mean(abs(t_est-t)) if external is None else None,RMS_before_um=rms(true-m['u'][:,2]).mean(),RMS_after_um=rms(true-after).mean(),tau=tau,strict=up))
    return res,props
if __name__=='__main__':
    x,y=compare(False);a,b=compare(True)
    save('secant.csv',x+a);save('retained.csv',y+b)
    for r in x+a:
        if r['geometry'] in ('on','off0') and r['t'] in (.5,1.):print(*(r[s]for s in ['soft','mode','geometry','t']),*(round(r[s],5) for s in ['FA','H_write','hit3','correct_write','wrong_write','RMS_after_um']))
