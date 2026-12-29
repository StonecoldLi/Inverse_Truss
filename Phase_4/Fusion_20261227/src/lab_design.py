"""Equal derived-observation design and source-sensor cost sensitivity."""
from common import *
from itertools import combinations
from scipy.stats import norm
def optimize():
    raw=read(R/'lab_static_um.csv')
    channels=np.array(list(raw[0])[5:])
    assert len(channels)==11
    a=np.array([[float(v[k]) for k in channels] for v in raw]).reshape(19,9,11)
    ii=np.arange(19);pairs=list(combinations(range(9),2));C=np.array(list(combinations(range(11),5)))
    B=(C[:,:,None]==np.arange(11)).sum(1)
    high=ii[::3]
    rows=[];detail=[]
    for name,h in [('high',high),('all',ii)]:
        I,J=[h[k] for k in np.triu_indices(len(h),1)]
        dist=(a[I]-a[J])**2
        groups=np.array([0]+[1+(i-1)//6 for i in range(1,19)])
        kinds=np.array([0]+[1+int((i-1)%6>=3) for i in range(1,19)])
        for profile,noise in [('equal',np.ones(11)),('independent_points',np.sqrt([1]*5+[2]*3+[1.5]*3)),('local_x5',np.array([1]*5+[5]*6)),('local_x10',np.array([1]*5+[10]*6))]:
            for method,ok in [('full',np.ones_like(I,dtype=bool)),('site',groups[I]!=groups[J]),('mechanism',(groups[I]==groups[J])&(kinds[I]!=kinds[J]))]:
                q=np.array([((dist[ok][:,i]+dist[ok][:,j])/(noise**2)@B.T).min(axis=0) for i,j in pairs])
                for rule in ['node','mixed']:
                    col=np.unravel_index(q.argmax(),q.shape)[1] if rule=='mixed' else 0
                    t=q[:,col].argmax();l,r=pairs[t]
                    val=q[t,col]**.5
                    v=((dist[ok][:,l]+dist[ok][:,r])/(noise**2)@B[col]).argmin()
                    x=dict(levels=name,noise=profile,objective=method,rule=rule,channels='|'.join(channels[C[col]]),load_a=(l+1)*2,load_b=(r+1)*2,min_um=val,lim_a=I[ok][v],lim_b=J[ok][v],sigma_for_pair95=val/(2*np.sqrt(2)*norm.ppf(.95)))
                    rows.append(x)
                    if profile=='equal' and method=='full':print(x)
                    if rule=='mixed' and method=='full' and profile=='equal':
                        # Evaluate the *same* layout under an assumed paired-frame noise model
                        for level,test in [('high',high),('all',ii)]:
                            for sd in [.02,.1,1.25,10.]:
                                for sens,scols,load in [('mixed',C[col],[l,r]),('nodes_same',np.arange(5),[l,r]),('nodes_best',np.arange(5),pairs[q[:,0].argmax()])]:
                                    template=a[test][:,load][:,:,scols].reshape(len(test),-1)
                                    gen=np.random.default_rng(5007)
                                    y=template[:,None,:]+np.sqrt(2)*sd*gen.standard_normal((len(test),1000,10))
                                    dist2=(template**2).sum(1)-2*y@template.T
                                    pred=test[dist2.argmin(2)]
                                    detail.append(dict(design=name,test=level,sd_um=sd,channels=sens,forced_state=np.mean(pred==test[:,None]),site=np.mean(groups[pred]==groups[test,None]),false_change=np.mean(pred[0]!=0)))
    save('lab_equal_cost.csv',rows);save('lab_forced_choice.csv',detail)
if __name__=='__main__':optimize()
