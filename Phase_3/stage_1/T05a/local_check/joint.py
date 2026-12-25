"""Correlation across admissible explanations. Use no priors on the unknown joint except the displayed finite sets."""
def blocks(m,measure,eta,offsets,data,alphas):
    # Rows are indexed by 18 magnitudes x a fixed list of nuisance settings; both bow signs covered.
    A='C06';B={'shared':'WX','fresh':'WX','reverse':'WmX','same_sign':'C11'}[measure]
    pad=errors()
    axial=2*max(pad[3:6])
    bend=2*math.sqrt(2)*max(pad[6],2*max(pad[3:5]))
    zlevels=[z for z in cfg['scales'] if abs(z-1)<eta+1.e-9]
    q=[]
    for r,d in itertools.product(abs_bow,grid):
        o=offsets[m,r]
        for a,h in itertools.product(alphas,['section','cowper']):
            bounds=[]
            for ld in (A,B):
                vals=[]
                for z in zlevels:
                    v=data[m,ld,('coupled',a,z,h)][d,r]
                    C=v['center_ue'];F=v['flex_ue']
                    def along(x):return (C+x*o*F)/(1-x*o*o)
                    g=max(v['grid_plus_ue'],v['grid_minus_ue'])*(1+abs(o))/(1-abs(o))
                    u0=.5*(C+along(1));u1=along(.5)
                    vals.append([min(u0,u1)-g,max(u0,u1)+g,F+o*C,g,v['mid_mm']-v['grid_mid_mm'],v['mid_mm']+v['grid_mid_mm']])
                bounds.append(np.array(vals))
            x,y=bounds
            u=min(y[:,0])-max(x[:,1])-axial;v=max(y[:,1])-min(x[:,0])+axial
            b=2*abs(y[:,2,None]-x[None,:,2])
            e=2*math.sqrt(2)*(x[:,3].max()+y[:,3].max())
            lb=max(0,b.min()-e-bend);ub=b.max()/(1-o*o)+e+bend
            q.append([u,lb,min(x[:,4])-pad[2],v,ub,max(x[:,5])+pad[2]])
    return np.array(q).reshape(18,-1,2,3)
def compare(x):
    # Signed gap of each two boxes in each of the three physical statistics.
    a=x[:,:,0];b=x[:,:,1]
    delta=a[:,None,:,None,:]-b[None,:,None,:,:]
    return np.maximum(delta,delta.transpose(1,0,3,2,4))
def err(noise,drift,tail,fresh):
    sigma=5*noise
    corr=.1 if drift else 0.
    read=np.array([sigma/2*math.sqrt(1+3*corr),sigma*2.,0.])*tail*math.sqrt(4. if fresh else 2.)
    # 2*sqrt(2)/(two axes and two films) is already included in component 2 before multiplying by the frame factor.
    # Keep the independent variance for the side difference, even though positive equicorrelation would reduce it.
    shifts=np.array([drift,2*math.sqrt(2)*drift,math.sqrt(2)*.05*noise*tail])
    return read,shifts
def requirements(delta,read,shifts,method):
    gap=delta-2*shifts
    need=np.full(gap.shape,np.inf)
    need[...,:2]=np.square((2*read[:2])/np.maximum(1e-30,gap[...,:2]))
    need[...,:2][gap[...,:2]<=0]=np.inf
    need[...,2][gap[...,2]>0]=0.
    axes={'strain_pos':[0,2],'strain_bend':[0,1],'all':[0,1,2],'bend_pos':[1,2]}[method]
    return need[...,axes].min(-1).max(axis=(2,3))
def reduce_tests(need):
    filt=need.copy()
    filt[~diff]=0.
    per=filt.max(axis=1)
    # Each nonzero magnitude represents two physically mirrored targets.
    full=np.array([per[[0,j,i,i+j]].max() for i in range(3,18,3) for j in [1,2]])
    return per,full
def nint(x):return '' if not np.isfinite(x) else math.floor(x)+1
index=[(d,r) for r in abs_bow for d in grid]
cl=np.array([mech(*key) for key in index])
diff=cl[:,None]!=cl[None,:]
weights=np.array([1 if not r else 2 for _,r in index])
def main():
    offsets,data=db()
    alphas=cfg['alpha']
    more=R/'joint_extra.csv'
    if mode=='extended':
        new=rows(more)
        assert all(v['valid']=='1' for v in new)
        alphas=sorted(set(alphas)|{float(v['alpha']) for v in new})
        for v in new:
            m=int(v['member']);d=float(v['d']);r=float(v['abs_bow'])
            key=(v['scheme'],float(v['alpha']),float(v['factor']),v['shear'])
            data[m,v['load'],key][d,r]={k:float(x) for k,x in v.items() if k not in ['scheme','shear','load']}
    records=[];minimum=[];rivals=[];compact=[]
    for m in specs:
        for eta in [0.,.01,.02]:
            for name in ['shared','fresh','reverse','same_sign']:
                configs=[('original',cfg['alpha'])]
                if mode=='extended':
                    if m!=322 or name not in ('shared','fresh'):continue
                    configs=[('interior',alphas)]
                for sample,alpha in configs:
                    x=blocks(m,name,eta,offsets,data,alpha)
                    delta=compare(x)
                    if m==322 and name=='shared' and eta==.01:
                        for i,(d,r) in enumerate(index):
                            for j,(a,h) in enumerate(itertools.product(alpha,['section','cowper'])):
                                compact.append(dict(d=d,bow=r,alpha=a,shear=h,axial_min=x[i,j,0,0],axial_max=x[i,j,1,0],
                                    bend_min=x[i,j,0,1],bend_max=x[i,j,1,1],position_min=x[i,j,0,2],position_max=x[i,j,1,2]))
                    for noise,drift,z in [(1,0,2),(2,0,2),(1,1,2),(2,1,2),(1,1,3),(2,1,3)]:
                        read,shift=err(noise,drift,z,name=='fresh')
                        for method in ['strain_pos','strain_bend','all','bend_pos']:
                            req=requirements(delta,read,shift,method)
                            per,quartets=reduce_tests(req)
                            base=dict(member=m,grid=sample,eta=eta,pair=name,noise=noise,tail=z,corr=.1 if drift else 0.,drift=drift,method=method)
                            minimum.append(dict(**base,cycles_HM10=nint(req[0,1]),cycles_L200_d25=nint(quartets[5]),
                                cycles_through_L200=nint(quartets[:6].max()),cycles_all=nint(quartets.max()),states_infinite=sum(weights[np.isinf(per)])))
                            for cycles in [1,2,4,8,16,32]:
                                scope=quartets<cycles
                                records.append(dict(**base,cycles=cycles,reads=cycles*(16 if name=='fresh' else 12)+(0 if method=='strain_bend' else 2),
                                   states=weights@(per<cycles),groups=2*scope.sum(),d10=2*scope[::2].sum(),d25=2*scope[1::2].sum(),
                                   L200_25=int(scope[5]),L200_10=int(scope[4]),max_bow_25=int(scope[9]),max_bow_10=int(scope[8])))
                            if m==322 and name=='shared' and eta==.01 and method in ('all','strain_pos'):
                                for i,(d,r) in enumerate(index):
                                    j=int(np.argmax(np.where(diff[i],req[i],-1.)))
                                    rivals.append(dict(**base,d=d,bow=r,mechanism=cl[i],closest_d=index[j][0],
                                        closest_bow=index[j][1],alternative=cl[j],cycles=nint(per[i])))
    for filename,t in [('conditional_protocol',records),('conditional_limits',minimum),('conditional_rivals',rivals),('conditional_boxes',compact)]:
        table(('extra_' if mode=='extended' else '')+filename+'.csv',t)
    print(len(records),len(minimum))
    for t in minimum:
        if t['member']==322 and t['pair']=='shared' and t['eta']==.01 and t['method'] in ('strain_pos','all') and t['noise']==1:
            print(t['grid'],t['tail'],t['drift'],t['method'],t['cycles_through_L200'],t['cycles_all'],t['states_infinite'])
