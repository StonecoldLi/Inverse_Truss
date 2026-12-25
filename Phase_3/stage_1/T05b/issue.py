"""Blind metering service. Construct all requests before accessing the private simulator state."""
def main():
    verify('node_commit.json')
    calls=[];keys=set()
    for q in rows('candidates.csv'):
        if q['known']=='1':continue
        for policy in ('fixed','guide'):
            chosen=unpack(q['fixed' if policy=='fixed' else 'top'])
            assert len(chosen)<=3 and len(chosen)==len(set(chosen))
            for j in chosen:
                calls.append(dict(id=q['id'],layout=q['layout'],policy=policy,member=j))
                keys.add((int(q['id']),j))
    keys=sorted(keys)
    table('requests.csv',calls)
    pin('request_commit.json',['node_commit.json','requests.csv'])
    truth=rows('truth.csv')
    g=load('graph.npz');a=load('profiles.npz')
    ix,m=np.array(keys,dtype=int).T;j=m-1
    src=[truth[i] for i in ix]
    assert np.array_equal([int(v['id'])for v in src],ix)
    h=np.array([int(q['member']) for q in src])-1
    same=h==j;active=h>=0
    d,r=[np.array([int(q[k])for q in src]) for k in ['di','ri']]
    # If no damage there is no privileged rod identity. All members remain on their axial branch.
    k0=(h.clip(min=0),d,r,slice(None),1)
    valid=np.array([int(v['valid'])for v in src],bool)
    z=np.zeros((len(keys),2))
    delta=np.where(active[:,None],a['dx_mm'][k0]-g['x'][h],z)
    x=g['x'][j]+g['J'][j,h,None]*delta
    c0=x*1000/g['length'][j,None]
    N=np.where(same[:,None],a['reaction_N'][k0],x*g['k'][j,None]/1000)
    C=np.where(same[:,None],a['center_ue'][k0],c0)
    F=np.where(same[:,None],a['flex_ue'][k0],z)
    o=np.where(same[:,None],a['offset'][k0],z)
    Y,Q=[np.where(same,a[k][k0][:,0],0.) for k in ['mid_mm','quarter_mm']]
    theta=np.where(same,[float(v['theta'])for v in src],0.)
    signal=dict(case=ix,member=m,theta=theta,x=x,N=N,C=C,F=F,o=o,Y=Y,Q=Q)
    out,frames=simulate(signal,cfg['seeds'][3])
    pack('frames.npz',**frames)
    for k,v in aggregate(load('frames.npz')).items():assert np.allclose(out[k],v,atol=1e-10,rtol=0,equal_nan=True)
    # Confirm physical key pairing after reordering on a deterministic subsample.
    ii=np.arange(len(keys)-1,-1,-113)
    check,_=simulate({k:v[ii]for k,v in signal.items()},cfg['seeds'][3])
    for k in check:assert np.allclose(check[k],out[k][ii],atol=1e-10,rtol=0,equal_nan=True)
    data=[];validation=[];errors=[]
    raw=frames['raw']
    cal_ok=np.all(abs(raw[:,:,0,5])<=50.,axis=1)
    for t,(i,member) in enumerate(keys):
        ok=bool(valid[t] and out['qc'][t])
        data.append(dict(id=i,member=member,**{k:v[t]for k,v in out.items() if k!='qc'},qc=int(valid[t]),force_zero=int(cal_ok[t])))
        if not ok:errors.append(fail(i,'meter','invalid',member))
        validation.append(dict(id=i,member=member,role='self' if same[t] else ('other' if active[t]else 'healthy'),
            deltaN_C=N[t,0]-g['N'][member-1,0],deltaN_W=N[t,1]-g['N'][member-1,1],dxC=x[t,0],dxW=x[t,1]))
    table('issued.csv',data);table('heldback.csv',validation);table('meter_errors.csv',errors,failkeys)
    pin('meter_commit.json',['node_commit.json','request_commit.json','issued.csv','intervals.npz','frames.npz','requests.csv'])
    print(len(keys),len(calls),len(errors),Counter(r['role']for r in validation))
