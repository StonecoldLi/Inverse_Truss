"""From each admissible nominal state to supports for candidate-local evidence."""
def main():
    verify('node_commit.json')
    g=load('graph.npz');p=load('profiles.npz')
    supported=p['valid'].reshape(336,-1).all(axis=1)
    def arr(k):return p[k].reshape(336,18,2,3)
    x,N,C,F,o=[arr(k)for k in ('dx_mm','reaction_N','center_ue','flex_ue','offset')]
    g1=arr('err_ue')*(1+abs(o))/(1-abs(o))
    u=1e6/g['ea'];c=g['rest']/g['ea']*1000
    a=c[:,None,None,None];b=u[:,None,None,None]
    t=.5*(C+(C+o*F)/(1-o*o));q=(C+.5*o*F)/(1-.5*o*o)
    lo=np.minimum(t,q)-.5-g1;hi=np.maximum(t,q)+.5+g1
    def span(v,w):
        return np.stack([v[:,:,1].min(2)-w[:,:,0].max(2),w[:,:,1].max(2)-v[:,:,0].min(2)],axis=2)
    V=span(lo+a*(x-arr('err_dx')-.002),hi+a*(x+arr('err_dx')+.002))
    Rf=span(lo-b*(N+arr('err_N')+2),hi-b*(N-arr('err_N')-2))
    def geometry(y,err):
        return np.stack([np.maximum(0,(y-err).min(2)),(y+err).max(2)],axis=-1)
    Y=geometry(arr('mid_mm')[:,:,0],arr('err_mid')[:,:,0]+.005)
    G=geometry(((arr('mid_mm')+2**.5*arr('quarter_mm'))*.5)[:,:,0],
        ((arr('err_mid')+.005+2**.5*(arr('err_quarter')+.005))*.5)[:,:,0])
    amp=F+o*C
    diff=2*abs(amp[:,:,1,:,None]-amp[:,:,0,None,:])
    e=2*2**.5*(1+2*g1.max(axis=(2,3)))
    S=np.stack([np.maximum(0,diff.min(axis=(2,3))-e),diff.max(axis=(2,3))/(1-o[:,:,0,0]**2)+e],axis=2)
    # Each candidate j also admits damage to any OTHER member. Compute the convex interval of
    # V for this straight nominal rod under all 335 x 17 paired alternatives and nominal health.
    basis=g['x'][:,:,None]*np.asarray(cfg['scales'])
    change=x-basis[:,None,:,:]
    original=V[:,0].copy()
    for j in range(336):
        delt=g['J'][j,:,None,None,None]*change
        dx=basis[j]+delt
        pad=.002+abs(g['J'][j,:,None,None,None])*arr('err_dx')
        mid=(1000/g['length'][j]+c[j])*dx
        half=.5+1000/g['length'][j]*(pad-.002)+c[j]*pad
        alt=span(mid-half,mid+half)
        alt[~supported]=original[j]
        alt[j]=original[j]
        V[j,0]=[alt[:,:,0].min(),alt[:,:,1].max()]
    assert (V[supported,0,0]<=original[supported,0]).all() and (V[supported,0,1]>=original[supported,1]).all()
    cols={'V':V,'F':Rf,'Y':Y,'G':G,'S':S}
    z=NormalDist().inv_cdf(.995)
    widths={}
    for k,n,frames in [('V',10,2),('V8',8,2),('fresh',7,4),('F',10,2)]:
        w=z*math.sqrt(frames*(.1+.9/n))
        widths[k]=(1+100*u+w*(2.5*math.sqrt(1.3)))if k=='F' else (1+.002*c+w*np.hypot(2.5*math.sqrt(1.3),.02*c))
    for k,r in [('Y',math.sqrt(2)*.05*z),('G',.05*z),('S',2*math.sqrt(2)+z*math.sqrt(2*4*25*.9*.19))]:
        widths[k]=np.full(336,r)
    pack('intervals.npz',**cols,**{'pad_'+k:h for k,h in widths.items()},coef=c,u=u,own_H=original,supported=supported)
    data=[];stats=[]
    for i in range(336):
        for j in range(18):
            data.append(dict(member=i+1,d=ds[j//6],r=rs[j%6],mech=mechanism(j//6,j%6),
                **{k+s:Q[i,j,h]for k,Q in cols.items()for h,s in enumerate(['lo','hi'])},
                **{'pad_'+k:r[i]for k,r in widths.items()}))
        stats.append(dict(member=i+1,H_low=original[i,0],H_high=original[i,1],other_low=V[i,0,0],other_high=V[i,0,1],
            growth=V[i,0,1]-V[i,0,0]-(original[i,1]-original[i,0])))
    table('bounds.csv',data);table('other_envelopes.csv',stats)
    print(len(data),'max expansion',max(q['growth']for q in stats))
