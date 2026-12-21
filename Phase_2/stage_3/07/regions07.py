"""Union of projected rectangles on a triangular grid. Units SI, projected coordinates in [0,1]."""
from common07 import *
from fractions import Fraction
import setup02 as o
from forces import grid
def split_union(rects):
    assert all(0<=a<b<=1 and 0<=c<d<=1 for a,b,c,d in rects)
    xx,yy=[sorted({v for r in rects for v in r[j:j+2]}) for j in (0,2)]
    return [(a,b,c,d) for a,b in zip(xx,xx[1:]) for c,d in zip(yy,yy[1:]) if
              any(l<=a and b<=h and u<=c and d<=v for l,h,u,v in rects)]
def clipped(face,box):
    # Sutherland-Hodgman with interpolation of the original barycentric functions.
    v=[list(p)+list(f) for p,f in zip(face,np.eye(3))]
    for j,lim in enumerate(box):
        out=[];ax=j//2;sgn=1-2*(j%2)
        for a,b in zip(v,v[1:]+v[:1]):
            t=sgn*(a[ax]-lim);s=sgn*(b[ax]-lim)
            if t>=0:out.append(a)
            if (t<0<s) or (s<0<t):
                r=t/(t-s);out.append([x+r*(y-x) for x,y in zip(a,b)])
        v=out
    z=np.zeros(3)
    if len(v)<3:return z
    p=np.array(v)
    for j in range(1,len(p)-1):
        a,b=p[j,:2]-p[0,:2],p[j+1,:2]-p[0,:2]
        z+=abs(a[0]*b[1]-a[1]*b[0])*(p[0,2:]+p[j,2:]+p[j+1,2:])/6
    return z
def integral(uv,rects):
    face=uv
    w=np.zeros(uv.shape[:2]);bb=split_union(rects)
    x,y=uv.min(1).T;X,Y=uv.max(1).T
    area=(X-x)*(Y-y)/2
    for a,b,c,d in bb:
        whole=(x>=a)&(X<=b)&(y>=c)&(Y<=d)
        w[whole]+=area[whole,None]/3
        for h in np.flatnonzero((x<b)&(X>a)&(y<d)&(Y>c)&~whole):w[h]+=clipped(face[h],(a,b,c,d))
    size=np.array([(b-a)*(d-c) for a,b,c,d in bb])
    center=np.array([[(a+b)/2,(c+d)/2] for a,b,c,d in bb])
    areaerr=abs(w.sum()-size.sum());momenterr=norm(np.einsum('ij,ijd->d',w,uv)-size@center)
    assert max(areaerr,momenterr)<2e-12 and w.min()>=-1e-15
    return w/area[:,None],areaerr,momenterr
def locations(t,m,n,part):
    out={}
    for kind in ('patch','point'):
        possible=[]
        for i,j in product(range(m),range(n)):
            d=int(kind=='patch')
            if not d and min(i,j)==0:continue
            x,y=Fraction(2*i+d,2*m),Fraction(2*j+d,2*n)
            if o.group_of(x,y)!=part:continue
            priority=hashlib.sha256(f'3102|{t}|{part}|{kind}|{x}|{y}'.encode()).hexdigest()
            possible.append((priority,dict(i=i,j=j,x=str(x),y=str(y))))
        assert len(possible)>=2,(t,kind,part)
        for k,(_,r) in enumerate(sorted(possible)[:2],1):out[f'L_{kind}_{k}']=r
    return out
def spatial(t,x,base,part):
    mat=grid(t,x);p=x['xyz_m'];m,n=np.array(mat.shape)-1
    a,b,c,d=[z.ravel() for z in [mat[:-1,:-1],mat[1:,:-1],mat[1:,1:],mat[:-1,1:]]]
    tri=np.vstack((np.column_stack((a,b,c)),np.column_stack((a,c,d))))
    uv=(p[tri,:2]-p[:,:2].min(0))/np.ptp(p[:,:2],axis=0)
    uv=np.rint(uv*[m,n])/[m,n]
    A=np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]])/2
    assert min(A[:,2])>0
    coord=locations(t,m,n,part) if part!='seen' else {}
    if part in ('train','dev'):assert o.locations(t,part)==coord
    rows=[];fields={}
    for key,s in o.specs('test' if part=='seen' else part).items():
        if part=='seen' and s['group']!='X':continue
        if key in base:fields[key]=base[key];continue
        k=s['kind']
        if k=='coeff':
            fields[key]=base['D']+s['coef']*base[s['wind']];continue
        w=s.get('ratio',0);reg=s.get('region')
        force=np.zeros_like(p)
        ea=em=0.
        if k=='point':
            h=coord[key];idx=mat[h['i'],h['j']]
            assert 3*idx+2 in x['free'];force[idx,2]=-1000.
            target=force.sum(0);moment=np.cross(p[idx],target)
        else:
            if k=='patch':
                i,j=[coord[key][a] for a in 'ij']
                box=[(i/m,(i+1)/m,j/n,(j+1)/n)]
            elif reg=='center_x':box=[((1-w)/2,(1+w)/2,0,1)]
            elif reg=='center_y':box=[(0,1,(1-w)/2,(1+w)/2)]
            elif reg=='both_x':box=[(0,w,0,1),(1-w,1,0,1)]
            elif reg=='four_corners':box=[(i,i+w,j,j+w) for i,j in product((0,1-w),repeat=2)]
            else:box=[(0,w,0,1)]
            weights,ea,em=integral(uv,box)
            if k=='W':density=175*A
            else:
                density=np.zeros_like(A)
                density[:,2]=-600*A[:,2] if k=='S' else -1000*m*n*A[:,2]/A[:,2].sum()
            np.add.at(force,tri.ravel(),(weights[:,:,None]*density[:,None,:]).reshape(-1,3))
            target=weights.sum(1)@density
            moment=np.cross(np.einsum('ij,ijd->id',weights,p[tri]),density).sum(0)
        scale=norm(force,axis=1).sum()
        err=norm(force.sum(0)-target)/scale;me=norm(np.cross(p,force).sum(0)-moment)/(scale*np.ptp(p,axis=0).max())
        assert max(err,me)<1e-10 and scale>0
        if k in ('point','patch'):assert abs(scale-1000)<1e-7
        fields[key]=force.ravel()+(base[s['wind']] if k=='W' else 0)
        rows.append(dict(tag=t,part=part,key=key,area=ea,first_moment=em,force=err,moment=me,**coord.get(key,{})))
    return fields,rows
def trial():
    # Corner placement deliberately differs from either held-out family.
    box=[(.03,.63,.17,.49),(.32,.87,.29,.76),(.03,.63,.17,.49)]
    uv=np.array([[[0,0],[1,0],[1,1]],[[0,0],[1,1],[0,1]]])
    a,_,_=integral(uv,box)
    expected=.60*.32+.55*.47-.31*.20
    assert abs(a.sum()/2-expected)<1e-14
    perm=[2,0,1]
    assert norm(integral(uv[:,perm],box[:2])[0]-a[:,perm])<1e-14
    rows=[]
    for t in o.dev:
        z=load(S/'02/work'/t/'forces.npz');x=load(R/'dev/inputs'/(t+'.npz'))
        base=dict(zip(o.B,z['reference'][:8]))
        base.update(zip(o.C,o.M@z['reference'][:8]))
        for part in ['train','dev']:
            fields,rs=spatial(t,x,base,part)
            for r in rs:
                k=r['key']
                f=z['F'][list(z['keys']).index(k)] if part=='dev' else z['reference'][8+o.addtrain.index(k)]
                r['node_relative']=rel(fields[k],f)
                assert r['node_relative']<1e-10,r
            rows+=rs
    table(R/'dev/integral.csv',rows)
    print(len(rows),max(a['node_relative'] for a in rows))
if __name__=='__main__':trial()
