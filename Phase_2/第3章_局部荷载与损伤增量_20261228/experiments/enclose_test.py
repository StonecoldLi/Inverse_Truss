"""Validate arithmetic on an exactly solved small truss, the 60 digit tests and two negative controls."""
from bridge import *
from enclosure import Q,Enclosure,defect,compare_ball,lower,upper,rootup
from refine import IterativeAccuracy

def simple():
    # Two free points, one cross-bar, and three independent ties per free point.
    P=np.array([[0,0,0],[2,0,0],[0,2,0],[0,0,3],[1,2,2],[2,2,1]],float)
    conn=np.array([(4,0),(4,1),(4,2),(4,3),(5,0),(5,1),(5,2),(5,3),(4,5)])
    m=len(conn);length=norm(P[conn[:,1]]-P[conn[:,0]],axis=1)
    F=np.array([np.arange(P.size)*.375-3,np.arange(P.size)[::-1]*1.125-2.5])
    return dict(xyz_m=P,connectivity=conn,area_m2=np.linspace(.002,.004,m),E_Pa=np.full(m,2.03e11),
                length_m=length,free=np.arange(12,18),fixed=np.arange(12),F=F)
def solve(A,b):
    T=np.column_stack([A,b]).tolist();n=len(T)
    for i in range(n):
        f=T[i][i];assert f
        T[i]=[v/f for v in T[i]]
        for j in range(n):
            if i==j:continue
            T[j]=[a-T[j][i]*c for a,c in zip(T[j],T[i])]
    return np.array(T,dtype=object)[:,n:]
frac=lambda a:np.vectorize(lambda x:Q(float(x)),otypes=[object])(a)
def toy():
    x=simple();I=[0,8];d=[.1,.03125]
    f=x['F'];df=np.linspace(.25,1.5,f.size).reshape(f.shape)
    ic=Influence(x,f,I);E=Enclosure(ic,width=4)
    require_ok=False
    try:defect([[(0,1)]],0,lambda y:y*0)
    except ValueError as err:require_ok='No conclusion' in str(err)
    assert require_ok
    bad=0
    for candidate in (np.array([0.,1.]),np.array([.1,.4]),np.array([.4,-.25])):
        try:next(E.evaluate(I,candidate,df,ic.Y[0]))
        except ValueError:bad+=1
    assert bad==2
    a=frac(ic.B.toarray());c=frac(ic.Bc.toarray());k=frac(ic.k)
    g=k.copy();g[I]*=1-frac(d)
    K=a.T@(k[:,None]*a);Kd=a.T@(g[:,None]*a)
    H=solve(K,np.eye(K.shape[0],dtype=int).astype(object))
    assert max(np.abs(H).sum(1))<=E.b
    F=frac(f);DF=frac(df)
    u0=solve(K,F[:,ic.f].T);u1=solve(Kd,(F[:,ic.f]+DF[:,ic.f]).T)
    dn=g[:,None]*(a@u1)-k[:,None]*(a@u0)
    v=(u1-u0,dn,c.T@dn-DF[:,ic.c].T)
    n=0
    for count,width in [(0,1),(1,2),(3,4),(3,7)]:
        E=Enclosure(ic,rounds=count,width=width)
        for j,(sets,rd) in enumerate(E.evaluate(I,d,df,ic.Y[0]*1.5)):
            for i,(centre,p,b) in enumerate(sets):
                z=v[i][:,j]
                assert sum((Q(q,1<<p)-t)**2 for t,q in zip(z,centre))<=b*b
                pred=[float(t)+1.e-8 for t in z]
                (s,t),bounds=compare_ball(centre,p,b,{'x':pred})
                truth=sum(m*m for m in z);err=sum((m-Q(h))**2 for m,h in zip(z,pred))
                u,w,g1,g2=bounds['x']
                assert u*u<=err<=w*w and s*s<=truth<=t*t
                if g2 is not None:assert g1*g1<=err/truth<=g2*g2
                n+=1
    assert n==24
    return dict(model='fractional linear solve',combinations=n,negative_controls=3,
                singular_rejection=require_ok,all_checked=True)
def check108():
    g='G108';x=bridge(g,True);F,keys,gamma=loading(x,g);ic=Influence(x,F,np.array([28,29,30]))
    e=Enclosure(ic);ref=IterativeAccuracy(ic)
    original=read(RES/'check108/high_precision.csv');records=[]
    for mem,level in [(29,.25),(30,.25),(31,.1),(31,.25)]:
        I=[mem-1];d=[level];base=ic.delta(I,d);corr=ref.delta(I,d)[0]
        for j,(C,rd) in enumerate(e.evaluate(I,d,np.zeros_like(F),base[0])):
            q=next(r for r in original if int(r['member'])==mem and r['key']==keys[j] and float(r['level'])==level)
            for l,k in enumerate('uNR'):
                _,b=compare_ball(*C[l],{'original':base[l][j],'iterative':corr[l][j]})
                for name,(a,h,r,t) in b.items():
                    value=float(q[k+'_'+name+'_rel'])
                    # Archived high-precision literature of this experiment was printed as binary64.
                    assert lower(r)<=value<=upper(t),(k,mem,level,name,value,lower(r),upper(t))
                    records.append(dict(member=mem,level=level,load=keys[j],channel=k,candidate=name,
                                        low=lower(r),high=upper(t),stored60=value))
    assert len(records)==48
    return records
def main(out):
    assert_fresh(out)
    tt=toy()
    rec=check108()
    dump(out/'rational.json',tt);table(out/'comparison.csv',rec)
    provenance(out/'environment.json',[__file__,ENGINE/'enclosure.py'])
    print(tt,len(rec))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)

