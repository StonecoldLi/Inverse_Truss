"""Single-case A0. No truth, score tables or generating stream access."""
execute(P/'core.py')
execute(P/'inference.py')
def check_observation(obs,s,p):
    assert set(obs)=={'z','strain'}
    assert all(set(t)=={'delta','valid','sigma'} for t in obs.values())
    parts=[]
    for key,expected in [('z',s),('strain',np.full(2,5.))]:
        t=obs[key]
        assert t['delta'].shape==(p,2) and np.array_equal(t['sigma'],expected)
        parts.append(validate(dict(delta_mm=t['delta'],valid=t['valid'],sigma_mm=t['sigma'])).reshape(p,2))
    return np.concatenate(parts).ravel()
def negative(s,p):
    tests=[]
    for k in ('truth','stream','nonfinite','invalid','wrong_shape','scale','mask_dtype'):
        packet={name:dict(delta=np.zeros((p,2)),valid=np.ones((p,2),bool),sigma=v.copy()) for name,v in [('z',s),('strain',np.full(2,5.))]}
        a=packet['strain']
        if k=='truth':packet['truth']=None
        if k=='stream':a['stream']=1
        if k=='nonfinite':a['delta'][0,1]=np.inf
        if k=='invalid':a['valid'][0,0]=False
        if k=='wrong_shape':a['delta']=a['delta'].T
        if k=='scale':a['sigma'][1]=4.
        if k=='mask_dtype':a['valid']=a['valid'].astype(float)
        try:check_observation(packet,s,p)
        except AssertionError:tests.append(k)
    assert len(tests)==7
    return tests
def diagnose(obs,model,s,p,ids,index,probe):
    start=tic()
    X,a,h,ix=model
    y=check_observation(obs,s,p)
    z=np.linalg.norm(y)
    b=X@y;c,d=coef(a,b,h)
    resid=np.sqrt(np.maximum(0,z*z+c*(a*c-2*b)))
    r,_=rank(resid,d,z,ix,ids)
    t1=ms(start)
    start=tic()
    prob,lo,hi,err=posterior(a,b,h,index.get(r['first']))
    t2=ms(start)
    trace={}
    if probe:
        # Independent direct residual with a coefficient computed per rod by explicit sums.
        aa=(X*X).sum(axis=1)
        bb=(X*y).sum(axis=1)
        cap=.8/(1-.8*h)
        coeff=np.divide(bb,aa,where=aa*cap**2>1e-14,out=np.zeros_like(aa)).clip(0,cap)
        norms=np.linalg.norm(y-X*coeff[:,None],axis=1)
        alt,_=rank(norms,coeff/(1+coeff*h),z,ix,ids)
        assert (set(alt['top'].split('|'))==set(r['top'].split('|')) and r['first']==alt['first']
                and r['tol_ok']==alt['tol_ok'] and r['group_n']==alt['group_n'])
        assert np.isclose(alt['score'],r['score'],atol=1e-7,rtol=1e-10)
        trace=dict(score_diff=abs(r['score']-alt['score']),top=alt['top'],first=alt['first'])
    return dict(**r,prob=prob,lo=lo,hi=hi,quad_err=err),dict(ms=t1,prob_ms=t2),trace
def main():
    allpred=[];times=[];direct=[];controls=[]
    for g in gs:
        with np.load(R/f'packet{g}.npz',allow_pickle=False) as f:
            assert set(f.files)==set('T h s ids U z y row'.split())
            T,h,s,ids,U,z,y,route=(f[k] for k in 'T h s ids U z y row'.split())
        m=len(ids);p=T.shape[1];index={k:i for i,k in enumerate(ids)}
        assert len(route)==len(set(route))==40 and len(index)==m and s.shape==(2,) and np.min(s)>=.01
        assert T.shape==(m,p,2) and U.shape==(m,2*p,2) and z.shape==(40,p,2) and y.shape==(40,2*p,2)
        assert h.shape==(m,) and h.min()>0 and h.max()<1+1e-7
        assert np.isfinite(T).all() and np.isfinite(U).all()
        controls.extend(dict(g=g,test=q,blocked=1) for q in negative(s,p))
        for k,name in enumerate(('strain','energy')):
            span=slice(k*p,(k+1)*p)
            X=np.concatenate((T/(np.sqrt(2)*s),U[:,span]/(np.sqrt(2)*5)),axis=1).reshape(m,-1)
            model=pack(X,h)
            for i,row in enumerate(route):
                key=dict(g=g,row=row,condition=name)
                obs=dict(z=dict(delta=z[i].copy(),valid=np.ones((p,2),bool),sigma=s.copy()),
                         strain=dict(delta=y[i,span].copy(),valid=np.ones((p,2),bool),sigma=np.full(2,5.)))
                result,t,control=diagnose(obs,model,s,p,ids,index,i%10==0)
                allpred.append(dict(**key,**result));times.append(dict(**key,**t))
                if control:direct.append(dict(**key,**control))
    assert len(allpred)==2400 and len(direct)==240 and len(controls)==210
    table('predictions.csv',allpred);table('timing.csv',times);table('direct.csv',direct);table('negative.csv',controls)
    return dict(n=len(allpred),negative=len(controls),direct=len(direct),max_abs=max(t['score_diff'] for t in direct))
