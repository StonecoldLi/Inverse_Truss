"""Multiprecision cross-check, triggered by tiny support changes in G108."""
from bridge import *
import mpmath as mp
def mpcheck(g,out,ndigits=60,mode='geometry'):
    mp.mp.dps=ndigits
    x=bridge(g);n=x['xyz_m'].size;m=len(x['connectivity']);f=x['free'].tolist();c=x['fixed'].tolist()
    I=np.array([28,29]);d=mp.mpf(1)/4
    F=x['F'];a=Influence(x,F,I)
    from_mp=lambda v:np.array([float(t) for t in v])
    mm=lambda w:mp.mpf(float(w))
    X=[[mm(h) for h in p] for p in x['xyz_m']]
    B,k=axial(x);B=B.toarray()
    edge=[];full=mp.matrix(n)
    for j,(u,v) in enumerate(x['connectivity']):
        t=[X[v][l]-X[u][l] for l in range(3)]
        ell=mp.sqrt(mp.fdot(t,t))
        kk=mm(x['E_Pa'][j])*mm(x['area_m2'][j])/ell if mode=='geometry' else mm(k[j])
        unit={int(3*node+l):sgn*t[l]/ell if mode=='geometry' else mm(B[j,3*node+l]) for sgn,node in [(-1,u),(1,v)] for l in range(3)}
        edge.append((unit,kk))
        for s,b1 in unit.items():
            for z,b2 in unit.items():full[s,z]+=kk*b1*b2
    def block(M,r,s):return mp.matrix([[M[u,v] for v in s] for u in r])
    eq=block(full,f,f);L=mp.cholesky(eq)
    def sol(L,b):
        z=mp.matrix(len(b),1)
        for i in range(len(b)):
            z[i]=(b[i]-mp.fsum(L[i,j]*z[j] for j in range(i)))/L[i,i]
        r=mp.matrix(len(b),1)
        for i in reversed(range(len(b))):
            r[i]=(z[i]-mp.fsum(L[j,i]*r[j] for j in range(i+1,len(b))))/L[i,i]
        return r
    us=[sol(L,mp.matrix([mm(y[j]) for j in f])) for y in F]
    sts=[];vals=[]
    for i in I:
        u,k1=edge[i]
        b=mp.matrix([u.get(a0,0) for a0 in f])
        h=sol(L,b)
        rho=k1*mp.fdot(b,h)
        kd=full.copy()
        for q,b1 in u.items():
            for s,b2 in u.items():kd[q,s]-=d*k1*b1*b2
        ld=mp.cholesky(block(kd,f,f))
        p=a.delta([i],[.25])
        y,z,_=refactor_change(x,F,a.B,a.Bc,a.k,a.Y,[i],np.array([.25]))
        for j,key in enumerate(x['keys']):
            now=sol(ld,mp.matrix([mm(F[j,t]) for t in f]))
            N0=k1*mp.fdot(b,us[j]);du=d*N0*h/(1-d*rho)
            assert mp.norm(du-(now-us[j]))<mp.mpf('1.e-45')
            r=block(kd,c,f)*now-block(full,c,f)*us[j]
            u2=block(kd,c,f)*du-mp.matrix([d*N0*u.get(s,0) for s in c])
            assert mp.norm(r-u2)<mp.mpf('1.e-40')
            rr=from_mp(r);size=norm(rr)
            dic=dict(g=g,member=i+1,key=key,mode=mode,dps=ndigits,ref_norm=size,
                 mp_rel=float(mp.norm(r-u2)/mp.norm(r)),dU_check=float(mp.norm(du-(now-us[j]))/mp.norm(du)))
            for meth,v in zip(('update','refactor','subtract'),(p[2][j],y[2][j],z[2][j]-a.Y[2][j])):
                dic[meth+'_abs']=norm(rr-v);dic[meth+'_rel']=norm(rr-v)/size
            sts.append(dic)
            for dof,num in zip(c,r):
                vals.append(dict(g=g,member=i+1,key=key,mode=mode,node=dof//3+1,axis='XYZ'[dof%3],delta_R_N=mp.nstr(num,52)))
    return sts,vals
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    out=cli.parse_args().out;assert_fresh(out);rs=[];vs=[]
    for mode in ['geometry','stored_coeff']:
        f,g=mpcheck('G108',out,60,mode)
        rs+=f;vs+=g
        print(mode,[(h['member'],h['key'],h['update_rel'],h['refactor_rel']) for h in f],flush=True)
    table(out/'mp60.csv',rs);table(out/'components.csv',vs)
    provenance(out/'environment.json',[__file__,ENGINE/'reanalysis.py'])
