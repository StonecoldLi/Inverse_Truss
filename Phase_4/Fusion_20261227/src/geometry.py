"""Manually seeded local lattice. Visible bottom reference surfaces, never centroids.
Rebuild separately on each epoch. The inner 20% of each span is excluded from ALL fits.
"""
from common import *
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
centres={'22':[-12.68,-30.46,10.65],'23':[41.05,-23.80,10.24],'24':[46.39,-.16,10.24]}
ij=np.array([(i,j) for j in range(-3,4) for i in range(-2,3) if (i+j)%2==0])
xy=ij*[6.,4.035]
edges=np.array([(i,j) for j,b in enumerate(ij) for i,a in enumerate(ij[:j]) if tuple(abs(a-b)) in [(1,1),(0,2)]])
def height(pt):
    x,y=pt.T
    return -.09*x+.122*y+.0009*x*x+.00115*y*y-.001*x*y
def robust(A,y,scale):
    return least_squares(lambda v:A@v-y,np.linalg.lstsq(A,y,rcond=None)[0],loss='soft_l1',f_scale=scale).x
def line(a,b,X,id,tag):
    L=np.linalg.norm(b-a);u=(b-a)/L;w=np.array([u[1],-u[0]])
    s=(X[:,:2]-a)@u/L;v=(X[:,:2]-a)@w;z=X[:,2];dz=z-height(X[:,:2])
    m=(s>.10)&(s<.90)&(abs(v)<.38)&(dz>-.17)&(dz<.60)
    s,v,z,dz=[q[m] for q in [s,v,z,dz]]
    train=abs(s-.5)>.1
    # Seek the surface in twelve training slices, then fit an affine plane.
    qs=[]
    for k in range(2,18):
        if 8<=k<12:continue
        mask=(s>=.05*k)&(s<.05*(k+1))&(abs(v)<.15)&(abs(dz)<.13)
        if mask.sum()<35:continue
        h,e=np.histogram(dz[mask],bins=np.arange(-.13,.132,.002))
        peak=e[gaussian_filter1d(h.astype(float),1.7).argmax()]+.001
        m=mask&(abs(dz-peak)<.012)
        qs.extend(np.where(m)[0])
    A=np.c_[np.ones(len(s)),s,v]
    beta=robust(A[qs],z[qs],.003)
    for width in (.016,.009,.006):
        fit=train&(abs(z-A@beta)<width)&(abs(v)<.175)
        beta=robust(A[fit],z[fit],.0025)
    h=z-A@beta
    # Two opposite side planes are fit independently. Intersect them with h = 0.
    B=np.c_[np.ones(len(s)),s,h]
    pars=[];count=[];ver=[]
    for side in [-1,1]:
        use=train&(h>.055)&(h<.40)&(v*side>.015)&(v*side<.29)
        c=robust(B[use],v[use],.010)
        for width in (.038,.015,.009):
            k=use&(abs(v-B@c)<width)
            c=robust(B[k],v[k],.003)
        pars.append(c);count.append(k.sum())
        ver.append(((~train)&(h>.055)&(h<.40)&(abs(v-B@c)<.012)).sum())
    cp=np.mean(pars,0);t0,t1=cp[0],cp[0]+cp[1]
    width=np.diff(pars,axis=0)[0]@[1,.5,0]
    mid=~train
    # keep ALL such points in the holdout strip; no screening by residual to fitted surface
    check=mid&(abs(v-(cp[0]+cp[1]*s))<.082)&(abs(dz)<.14)
    err=abs(h[check]);q50,q90=np.quantile(err,[.5,.9]) if len(err) else (np.inf,np.inf)
    p=a+t0*w;q=b+t1*w;d=q-p;normal=np.array([d[1],-d[0]])/np.linalg.norm(d)
    hyp=normal@p
    grad=beta[1]*u/L+beta[2]*w;zv=beta[0]-grad@a
    row=dict(epoch=tag,edge=id,fit_n=int(fit.sum()),hold_n=len(err),hold_Q50=q50,hold_Q90=q90,hold_within_01=np.mean(err<=.01) if len(err) else 0.,side_n_min=min(count),side_check_min=min(ver),width=width,t0=t0,t1=t1,z0=beta[0],z1=beta[0]+beta[1],max_plane_slope=max(abs(c[2]) for c in pars))
    row['admit']=int(len(err)>=60 and q50<=.010 and q90<=.035 and min(count)>=100 and min(ver)>=25 and .20<width<.34 and max(abs(c[2]) for c in pars)<.24 and max(abs(t0),abs(t1))<.16)
    return row,(normal,hyp,grad,zv)
def extract(tag):
    shift=centres[tag]
    X=np.load(W/f'patch{tag}.npy').astype(float)-shift
    X=X[(abs(X[:,2]-height(X[:,:2]))<.8)]
    tree=cKDTree(X[:,:2]);rows=[];planes=[]
    for j,(lo,hi) in enumerate(edges):
        a,b=xy[lo],xy[hi];x=X[tree.query_ball_point((a+b)/2,.41*np.linalg.norm(b-a))]
        row,plane=line(a,b,x,j+1,tag);planes.append(plane)
        row.update(node_i=lo+1,node_j=hi+1)
        rows.append(row)
    nodes=[];coord=[]
    for i,seed in enumerate(xy):
        attached=np.where((edges==i).any(1))[0]
        keep=[j for j in attached if rows[j]['admit']]
        A=np.array([planes[j][0] for j in keep]).reshape(-1,2);y=np.array([planes[j][1] for j in keep])
        cond=np.linalg.cond(A) if len(A)>1 else 1.e9
        if cond<8:
            x=robust(A,y,.005)
            zv=np.array([planes[j][2]@x+planes[j][3] for j in keep])
            pos=np.r_[x,np.median(zv)]+shift
            res=np.linalg.norm(A@x-y)/len(keep)**.5
            scatter=np.ptp(zv)
        else: pos=np.repeat(np.nan,3);scatter=res=np.nan
        nodes.append(dict(epoch=tag,node=i+1,I=ij[i,0],J=ij[i,1],x=pos[0],y=pos[1],z=pos[2],n=len(keep),condition=cond,xy_rms=res,z_range=scatter))
        coord.append(pos)
    coord=np.array(coord)
    for j,(lo,hi) in enumerate(edges):
        rows[j]['chord']=np.linalg.norm(coord[hi]-coord[lo])
    print(tag,len(coord),len(edges),sum(q['admit'] for q in rows),'accepted')
    save(f'edges{tag}.csv',rows);save(f'nodes{tag}.csv',nodes)
    return coord,rows
if __name__=='__main__':
    a,e=extract('22');b,f=extract('23')
    rows=[]
    for y,z in zip(e,f):
        rows.append(dict(edge=y['edge'],i=y['node_i'],j=y['node_j'],admit=y['admit']*z['admit'],L22=y['chord'],L23=z['chord'],gap=z['chord']-y['chord']))
    save('chords.csv',rows)
    print('abs gap',np.nanpercentile([abs(x['gap']) for x in rows if x['admit']],[0,25,50,75,90,100]))

