"""Untruncated raw projection via exact binary Gram and fraction-free normal equations."""
from setup02 import *
from Phase_2.src.p2_schema.load_space import _space,_refine_space
from math import sqrt
import time

def gram(Z):
    # Dot products in signed base 2^18. Every limb product sum is an exact FP64 integer.
    assert np.isfinite(Z).all() and len(Z)<2**16
    _,e=np.frexp(Z);ex=53-np.where(Z!=0,e,1000).min(0)
    z=np.ldexp(Z,ex)
    assert np.isfinite(z).all() and np.all(np.floor(z)==z)
    layers=[]
    while np.any(z):
        hi=np.trunc(z/262144)
        layers.append(np.ascontiguousarray(z-hi*262144));z=hi
    H=np.zeros((len(ex),len(ex)),object)
    for i,a in enumerate(layers):
        for j,b in enumerate(layers[:i+1]):
            w=(a.T@b).astype(np.int64).astype(object)
            H+=(w if j==i else w+w.T)*(1<<(18*(i+j)))
    return H,ex

def solve(A,V,unit):
    # Unit vectors may be orthogonally removed by restricting every remaining column
    # to the complementary rows. Restore their coefficients after exact elimination.
    keep=np.ones(len(A),bool)
    keep[unit]=False
    n=A.shape[1];m=V.shape[1]
    H,ex=gram(np.column_stack((A,V))[keep])
    # The norms for the original candidate include the unit-vector rows.
    ref=[sum((Fraction(float(f))**2 for f in v),Fraction(0)) for v in V[unit].T]
    a=H[:n].tolist()
    p=1;ids=[]
    for i in range(n):
        r=a[i];d=r[i]
        assert d>=0
        if not d:continue
        ids.append(i)
        for h in range(i+1,n):
            row=a[h];v=row[i]
            row[i+1:]=[(b*d-c*v)//p for b,c in zip(row[i+1:],r[i+1:])]
        p=d
    sol=np.zeros((n,m),object)
    for i in ids[::-1]:
        rhs=np.array(a[i][n:],object)*p
        rhs=rhs-np.array(a[i][i+1:n],object)@sol[i+1:]
        sol[i]=rhs//a[i][i]
    assert np.array_equal(H[:n,:n]@sol,p*H[:n,n:])
    scores=[];cs=[]
    for j in range(m):
        co=[Fraction(int(k),int(p))*Fraction(2)**int(r-ex[n+j]) for k,r in zip(sol[:,j],ex[:n])]
        for h in unit:
            co.append((Fraction(float(V[h,j]))-sum(Fraction(float(z))*w for z,w in zip(A[h],co[:n])))/-1000)
        cs.append(list(map(float,co)))
        # Explicit squared residual of the exact vectors in the Gram metric.
        D=H[n+j,n+j]
        inner=H[n+j,:n]@sol[:,j]
        sq=D*p*p-2*p*inner+sol[:,j]@H[:n,:n]@sol[:,j]
        assert sq>=0
        pow2=Fraction(2)**int(2*ex[n+j])
        den=D+ref[j]*pow2
        assert den>0
        exact=Fraction(sq,p*p)/den
        scores.append((sqrt(float(exact)),bool(exact>=Fraction(9,100))))
    return scores,cs,ids

def run(t):
    root=Path('work')/t
    x=geometry(t);free=x['free'];z=unpack(root/'forces.npz')
    F=dict(zip(z['keys'],z['F']));T=dict(zip(B+addtrain,z['reference']))
    info=index(read(OUT/root/'loads.csv'),'key')
    assert all(r['zero_free']=='0' for r in info.values())
    cases={k:F[k] for k in (addtrain if t in train else dv)}
    delta={}
    for k,s in (tr if t in train else dv).items():
        if s['kind']=='W':
            delta['delta_'+k]=F[k]-T[s['wind']]
    cases.update(delta)
    unit=[];points={}
    for item in prior.get(t,[]):
        j=int(item['free_col0']);assert free[j]==int(item['dof0'])
        g=np.zeros_like(F['C01']);g[free[j]]=-1000
        unit.append(j);points['01_'+item['load']]=g
    assert len(set(unit))==len(unit)
    refs={'old8':{k:T[k] for k in B}}
    if t in dev:
        # Training positions use a separate namespace. Equal slot labels do not mean equal loads.
        T={('mapped_train/'+k if k.startswith('L_') else k):v for k,v in T.items()}
        assert not set(T)&set(dv)
        refs['mixed20']=T
        refs['contact']={**T,**{k:F[k] for k in C},**points}
        refs['planned']={**T,**{k:F[k] for k in C+primary},**points}
    allrows=[];details={}
    for name,ref in refs.items():
        ar=np.column_stack(list(ref.values()));A=ar[free]
        Q,valid,ev=_space(A);full=_space(ar)[2]
        assert not ev['rank_sensitive'] and not full['rank_sensitive']
        present=unit if name in ('contact','planned') else []
        for key in cases.keys() & ref.keys():
            assert np.array_equal(cases[key],ref[key]),(t,key,'same name, different vector')
        keys=[k for k in cases if k not in ref]
        V=np.column_stack([cases[k][free] for k in keys])
        scores,rawcoeff,piv=solve(A[:,:len(ref)-len(present)],V,present)
        rank=len(piv)+len(present)
        projected=Q.T@V
        etas=norm(V-Q@projected,axis=0)/norm(V,axis=0)
        details[name]=dict(names=list(ref),full=full,free=ev,raw_pivots=piv,unit_rows=present,
                  candidates=keys,normalized_coeff_N=projected.T,raw_coeff_display=rawcoeff)
        for k,f in cases.items():
            derived=k in delta;key=k.removeprefix('delta_')
            r=info[key]
            seen=k in ref
            known=k in C or k.startswith('CP_')
            reason='derived' if derived else 'known_combination' if known else 'prior_point' if r.get('collision01')=='1' else 'new'
            row=dict(**meta(t),space=name,key=k,group=r['group'],kind=r['kind'],side=r.get('side',''),
                     derived=int(derived),n_columns=len(ref),rank=ev['rank'],cutoff=ev['rank_cutoff'],raw_rank=rank,
                     free_N=norm(f[free]),source_class=reason,seen_in_reference=int(seen))
            if not seen:
                i=keys.index(k);raw,passes=scores[i];eta=etas[i]
                assert abs(eta-.30)>1e-12,(t,name,k,eta)
                assert raw<=eta+1e-10,(t,name,k,raw,eta)
                ok=bool(eta>=.30 and passes)
                dist=norm(A-f[free,None],axis=0)/np.maximum(norm(A,axis=0),norm(f[free]))
                j=int(dist.argmin())
                row.update(eta=eta,eta_raw=raw,dual_ge_030=int(ok),nearest_reference=list(ref)[j],
                           nearest_rel=dist[j],duplicate=int(dist[j]<=1e-8),new=int(ok and reason=='new' and dist[j]>1e-8))
                if r['kind']=='W' and not derived and records[t]['family']=='F1':
                    bound=87.5/np.hypot(250,350)
                    alt=(T[r['wind']]-.175*T['Lr'])[free]
                    witness=norm(f[free]-alt)/norm(f[free])
                    assert raw<=witness+1e-12 and witness<=bound+1e-12
                    row.update(bound_raw_F1=bound,witness_rel=witness)
            else:row.update(new=0)
            allrows.append(row)
    table(root/'projection.csv',allrows);dump(root/'spaces.json',details)

if __name__=='__main__':
    ts={'pilot':pilot,'rest':order[len(pilot):],'dev':dev}[sys.argv[1]]
    for i,t in enumerate(ts):
        tt=time.perf_counter();run(t)
        if i%10==0 or t in dev:print(t,round(time.perf_counter()-tt,2),flush=True)

