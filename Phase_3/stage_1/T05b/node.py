def propose(score):
    order=np.argsort(-score,kind='stable')
    slots=[];idx=0;cuts=[]
    while idx<3:
        last=idx+1
        while last<len(order) and score[order[idx]]-score[order[last]]<=cfg['tau']:last+=1
        if last>3:
            cuts=order[idx:last].tolist();break
        slots+=order[idx:last].tolist()
        idx=last
    return slots,cuts
def main():
    g=load('graph.npz');p=load('profiles.npz');obs=load('node_obs.npz')['obs']
    delta=p['dx_mm'][...,1].reshape(336,18,2)-g['x'][:,None,:]
    ok=p['valid'][...,1].all(3).reshape(336,18)
    signal=delta[:,:,:,None]*g['T'][g['zz']].T[:,None,None,:]
    rng=np.random.default_rng(cfg['seeds'][2])
    cal=rng.standard_normal((cfg['health'],2,72))
    sigma=np.sqrt(2)*g['sigma']
    rows0=[];settings=[];per=[];errors=[];detail={};hyp=[]
    for known,layout in itertools.product([False,True],cfg['layouts']):
        selected=np.array([3,12,15]if known else list(range(1,18)))
        # order d x abs_bow. One third of damage prior per mechanism.
        mult=np.array([1 if known else (5 if j<6 else 2 if j%6==0 else 10) for j in selected])
        logw=np.log(1/(336*3*mult))
        A=(signal[:,selected,:,:layout]/sigma[None,None,:,None]).reshape(-1,2*layout)
        mask=ok[:,selected].reshape(-1)
        A[~mask]=0.
        base=-.5*np.sum(A**2,axis=1)
        base[~mask]=-np.inf
        def stat(z):
            return (z.reshape(-1,layout*2)@A.T+base).reshape(len(z),336,-1)
        values=np.concatenate([stat(cal[k:k+96,:,:layout]).max(axis=(1,2))for k in range(0,len(cal),96)])
        rank=math.ceil((len(cal)+1)*.95)
        threshold=max(0.,np.sort(values)[rank-1])
        settings.append(dict(layout=layout,known=int(known),calibration=len(values),order=rank,threshold=threshold,
            over=int((values>threshold).sum()),templates=len(A),measurements=4*layout))
        key=('k' if known else 'u')+str(layout)
        detail['cal_'+key]=values
        X=obs[:,:,:layout]/sigma[:,None]
        mat=[]
        for i,x in enumerate(X):
            begin=time.perf_counter_ns()
            valid=np.isfinite(x).all() and mask.any()
            val=stat(np.nan_to_num(x)[None])[0]
            score=val.max(1);slots,cuts=propose(score) if valid else ([],[])
            if not valid:errors.append(fail(i,'node','invalid_input','',layout,key))
            if cuts:errors.append(fail(i,'node','tie_cut',ids(np.array(cuts)+1),layout,key))
            alarm=int(valid and score.max()>threshold)
            pr=float(expit(logsumexp(val+logw)+math.log(3))) if valid else .75
            idx=np.array(slots,dtype=int)
            row=dict(id=i,layout=layout,known=int(known),alarm=alarm,top=ids(idx+1),cut=ids(np.array(cuts,dtype=int)+1),
             leads=ids(idx[score.max()-score[idx]<=cfg['tau']]+1),fixed=ids(g['fixed']),p=pr,valid=int(valid),
             best=score.max(),threshold=threshold,scores='|'.join(str(y)for y in score[idx]))
            rows0.append(row)
            per.append(dict(phase='node',layout=layout,known=int(known),id=i,ns=time.perf_counter_ns()-begin))
            mat.append(val)
        detail['ll_'+key]=np.array(mat)
        detail['idx_'+key]=selected
    table('candidates.csv',rows0)
    pack('candidates_detail.npz',**detail)
    table('thresholds.csv',settings);table('node_errors.csv',errors,failkeys)
    table(LOG/'performance.csv',per)
    pin('node_commit.json',['candidates.csv','candidates_detail.npz','thresholds.csv','graph.npz','profiles.npz','node_obs.npz','plan.md','node.py'])
    print(settings,len(errors),sha(R/'candidates.csv'))
