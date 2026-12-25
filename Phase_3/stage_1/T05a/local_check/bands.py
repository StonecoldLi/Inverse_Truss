"""Stiffen the check by allowing a whole box per adjacent joint-stiffness band."""
from statistics import NormalDist
def add_data(data,filename):
    extra=rows(filename)
    assert all(v['valid']=='1' for v in extra)
    for v in extra:
        key=(v['scheme'],float(v['alpha']),float(v['factor']),v['shear'])
        data[int(v['member']),v['load'],key][float(v['d']),float(v['abs_bow'])]={k:float(y) for k,y in v.items() if k not in ['scheme','shear','load']}
def adjacent(x,y):
    x=x.reshape(18,8,2,2,3)
    y=y.reshape(18,7,2,2,3)
    raw=np.concatenate([x[:,:-1],x[:,1:]],axis=2)
    def cover(t):
        return np.stack([t[:,:,:,0].min(2),t[:,:,:,1].max(2)],axis=2)
    lo=cover(raw);mid=cover(y)
    q=np.maximum(lo[:,:,0]-mid[:,:,0],mid[:,:,1]-lo[:,:,1])
    return lo,cover(np.concatenate([raw,y],axis=2)),q
def main():
    off,data=db()
    add_data(data,'joint_extra.csv')
    add_data(data,'midpoint.csv')
    alpha=[0,.25,.5,1,2,4,7,10]
    mid=[.5*(x+y) for x,y in zip(alpha,alpha[1:])]
    x=blocks(322,'shared',.01,off,data,alpha)
    y=blocks(322,'shared',.01,off,data,mid)
    original,enlarged,excess=adjacent(x,y)
    z95=NormalDist().inv_cdf(.995)
    desc=[];limits=[];checks=[];details=[];bins=[]
    for k,(d,r) in enumerate(index):
        for i,a in enumerate(alpha[:-1]):
            left,right=enlarged[k,i]
            checks.append(dict(d=d,bow=r,alpha_left=a,alpha_right=alpha[i+1],mid=mid[i],max_extra_ue=excess[k,i,0],
                max_bending_extra_ue=excess[k,i,1],max_position_extra_mm=excess[k,i,2],outside=int(excess[k,i].max()>1e-9)))
            bins.append(dict(d=d,bow=r,alpha_left=a,alpha_right=alpha[i+1],ax_low=left[0],bend_low=left[1],mid_low=left[2],
                 ax_high=right[0],bend_high=right[1],mid_high=right[2]))
    for model,box in [('endpoints',original),('band',enlarged)]:
        delta=compare(box)
        for noise,drift,z,reference in itertools.product([1,2],[0,1],[2.,z95,3.],['shared','fresh']):
            read,shift=err(noise,drift,z,reference=='fresh')
            for method in ['strain_pos','strain_bend','all']:
                req=requirements(delta,read,shift,method)
                per,Q=reduce_tests(req)
                key=dict(domain=model,reference=reference,method=method,noise=noise,z=z,drift=drift,corr=.1 if drift else 0.)
                def cost(n):
                    return (12 if reference=='shared' else 16)*n+(2 if method!='strain_bend' else 0) if n else ''
                need=nint(Q.max())
                limits.append(dict(**key,HM10=nint(req[0,1]),L200_25=nint(Q[5]),L200_10=nint(Q[4]),
                    through_L200=nint(Q[:6].max()),through_L100=nint(Q[:8].max()),all_cycles=need,all_cost=cost(need),
                    groups_inf=2*int(sum(np.isinf(Q))),states_inf=weights@np.isinf(per)))
                for n in sorted(set([1,2,3,4,5,8,9,12,16,24,32,48,64]+[k for k in map(nint,(Q.max(),Q[:6].max())) if k and k<=200])):
                    axes={'strain_pos':[0,2],'strain_bend':[0,1],'all':[0,1,2]}[method]
                    # Re-evaluate using intervals for that n, without inverting the repetition formula.
                    margin=delta[...,axes]-2*(shift+read/math.sqrt(n))[axes]
                    works=(margin>0).any(-1).all((2,3))
                    assert np.array_equal(works,req<n)
                    hits=(Q<n)
                    desc.append(dict(**key,cycles=n,readings=cost(n),states=weights@(per<n),groups=2*sum(hits),
                        through_L200=2*sum(hits[:6]),d10=2*sum(hits[::2]),d25=2*sum(hits[1::2]),
                        L200_d25=int(hits[5]),L200_d10=int(hits[4]),L50_d10=int(hits[8]),L50_d25=int(hits[9])))
                if model=='band' and method=='all' and reference=='shared' and drift==1:
                    for i,(d,r) in enumerate(index):
                        j=int(np.argmax(np.where(diff[i],req[i],-1.)))
                        details.append(dict(**key,d=d,bow=r,mechanism=cl[i],alt_d=index[j][0],alt_bow=index[j][1],alt=cl[j],cycles=nint(per[i])))
    table('band_boxes.csv',bins);table('band_check.csv',checks);table('band_limits.csv',limits);table('band_protocol.csv',desc)
    table('band_rivals.csv',details)
    print('outside',sum(r['outside'] for r in checks),len(checks),'max',excess.max(axis=(0,1)))
    for r in limits:
        if r['domain']=='band' and r['drift']==1 and r['reference']=='shared':
            print(r['method'],r['noise'],round(r['z'],4),r['HM10'],r['L200_25'],r['through_L200'],r['through_L100'],r['all_cycles'],r['all_cost'])
