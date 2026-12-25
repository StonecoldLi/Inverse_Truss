"""Measurement side only. Only generate the registered physical channels."""
def position(q,y,theta,stream,i,j):
    return np.outer([q,y,q],[math.cos(theta),math.sin(theta)])+.05*rng(stream,i,j).standard_normal((3,2))
def precise(x,c,F,o,theta,stream,i,j):
    cs,sn=math.cos(theta),math.sin(theta)
    axis=np.array([cs,-cs,sn,-sn])[None,:]
    film=(c[:,None]+axis*F[:,None])/(1.-axis*o[:,None])
    e=rng(stream,i,j).standard_normal((11,3,6))
    a,b=math.sqrt(.1),math.sqrt(.9)
    v=a*e[:1]+b*e[1:]
    raw=np.empty((10,3,5))
    raw[:,:,:4]=5*(a*v[:,:,4:5]+b*v[:,:,:4])
    raw[:,:,4]=.02*v[:,:,5]
    raw[:,1:,:4]+=film
    raw[:,1:,4]+=x
    return raw
