"""Controls executed with the same gate implementation as the main replay."""
def controls():
    log=[]
    def reject(name,fn):
        try:fn()
        except ValueError as e:
            if not str(e).startswith('observation contract'):raise
        else:raise AssertionError(name)
        log.append(dict(case=name,type='reject',passed=1))
    def positive(name,y,goal):
        assert np.allclose(y,goal,rtol=1.e-12,atol=1.e-12),name
        log.append(dict(case=name,type='pass',passed=1))
    s=np.array([.02,.04])
    Z=np.arange(1.,13.).reshape(3,2,2)
    d=np.array([[.04,.05],[.07,-.03]])
    obs=packet(d,s)
    simple=Gate('z',3,2,Z=Z,sigma=s)
    for k in ['truth','member','g','row','group','stream','D0','target','damage','hidden','extra_C06_mm','baseline','current']:
        reject('extra_'+k,lambda:simple({**obs,k:1}))
    for k in obs:
        reject('missing_'+k,lambda:simple({a:b for a,b in obs.items() if a!=k}))
    for label,chg in [('nan',dict(delta_mm=d*np.nan)),('infinite',dict(delta_mm=np.full_like(d,np.inf))),
                      ('batched',dict(delta_mm=d[None,...])),('dtype',dict(delta_mm=d.astype('f'))),
                      ('mask_dtype',dict(valid=np.ones_like(d))),('mask_shape',dict(valid=np.ones(4,bool))),
                      ('missing_Z',dict(valid=np.eye(2,dtype=bool))),('sigma_axis',dict(sigma_mm=s[None,:])),
                      ('null_noise',dict(sigma_mm=s*0)),('other_scale',dict(sigma_mm=s*2)),
                      ('swapped_loads',dict(loads=('W+X','C06'))),('wrong_load',dict(loads=('C06','X')))]:
        reject(label,lambda:simple({**obs,**chg}))
    reject('bad_template',lambda:Gate('z',3,2,Z=Z*np.nan,sigma=s))
    reject('bad_nominal_shape',lambda:Gate('z',3,3,Z=Z,sigma=s))
    reject('zero_sigma',lambda:Gate('z',3,2,Z=Z,sigma=s*0))
    reject('unknown_direction',lambda:Gate('projected',3,2,Z=Z,sigma=s,direction=d*0))
    reject('unused_channels',lambda:Gate('z',3,2,Z=Z,sigma=s,strain=Z))
    for kind,common in [('repeat_shared',1),('repeat_ind',0)]:
        repeat=Gate(kind,3,2,Z=Z[:,:,:1],sigma=s[:1])
        repeat_obs=packet(d,s[:1],('C06','C06'))
        reject(kind+'_different_load',lambda:repeat(dict(repeat_obs,loads=('C06','W+X'))))
        y,t=repeat(repeat_obs).static
        Q=np.linalg.inv(s[0]**2*np.array([[2,common],[common,2]]))
        raw=np.repeat(Z[:,:,:1],2,axis=2)
        positive(kind+'_mm',y@y,np.sum(d*(d@Q)))
        positive(kind+'_template',t@t.T,np.einsum('mij,nij->mn',raw@Q,raw))
        positive(kind+'_cross',t@y,np.einsum('mij,ij->m',raw,d@Q))
    ext=dict(obs,extra_C06_mm=np.array([.2]),valid_extra=np.array([True]))
    col=Z[:,0,0]
    reject('extra_no_read',lambda:simple(obs,extension=(0,col,True)))
    reject('extra_no_baseline',lambda:simple(ext,extension=(3,col,True)))
    reject('extra_wrong_template',lambda:simple(ext,extension=(0,col*3,True)))
    reject('extra_nonfinite',lambda:simple(dict(ext,extra_C06_mm=np.array([np.nan])),extension=(0,col,False)))
    reject('extra_unavailable',lambda:simple(dict(ext,valid_extra=np.array([False])),extension=(0,col,True)))
    for common in (True,False):
        y,t=simple(ext,extension=(0,col,common)).extra
        L=np.linalg.cholesky(s[0]**2*np.array([[2,int(common)],[int(common),2]]))
        pos='extra_'+str(common)
        positive(pos+'_delta',y,np.linalg.solve(L,[d[0,0],.2])[1])
        positive(pos+'_template',t,np.linalg.solve(L,np.stack([col,col]))[1])
    freq=np.arange(18.).reshape(3,6)
    mat=np.arange(36.).reshape(3,12)
    use=np.array([False,True,False,False,True,False])
    modes=Gate('joint',3,2,Z=Z,sigma=s,freq=freq,shape=mat)
    z=dict(obs,valid_modes=use,freq_white=freq[0],shape_white=mat[0])
    y,t=modes(z).modal
    for label,chg in [('missing_modes',dict(valid_modes=use&False)),('mask_length',dict(valid_modes=use[:5])),
                      ('shape_axis',dict(shape_white=mat[0].reshape(6,2))),('masked_nan',dict(freq_white=np.where(use,1.,np.nan))),
                      ('freq_units',dict(freq_hz=freq[0]))]:
        reject(label,lambda:modes(dict(z,**chg)))
    gate2=Gate('joint',3,2,Z=Z,sigma=s,freq=np.where(use,freq,-23.),shape=np.where(np.repeat(use,2),mat,-31.))
    y1,t1=gate2(dict(z,freq_white=np.where(use,freq[0],33.),shape_white=np.where(np.repeat(use,2),mat[0],-7.))).modal
    positive('masked_value_invariance',y1,y)
    positive('masked_template_invariance',t1,t)
    positive('mask_order',y,[1.,4.,2.,3.,8.,9.])
    return log
