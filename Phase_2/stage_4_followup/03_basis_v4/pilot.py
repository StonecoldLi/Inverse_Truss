"""Training-only basis preparation and convergence diagnostic, no model fitting or development labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from coarse import *
def experiment():
    lib=view('train');rows=[]
    for fam in ('F1','C1','C2'):
        for s in (1,2,3):
            t=f'train_{fam}_S{s}_01'; x=lib.inputs(t);y=vals(lib.targets(t))
            B,C,k,K=system(x);V,phi,D=geometric(x,k,K)
            for wt,T in [('weighted',phi),('plain',shapes(x)[0])]:
                steps=(8,16,32,64,96)
                for j,A in zip([0,*steps],[0,*increments(V,T,D,K,steps)]):
                    d={};p=ritz(x,x['F'],V+A,B,C,k,K,d)
                    e=np.stack([norm(z-r,axis=1)/norm(r,axis=1) for z,r in zip(p,y)])
                    w=e.mean(0)
                    rows.append(dict(tag=t,weight=wt,step=j,slots=w.mean(),template=w[8:38].mean(),snow=w[38:42].mean(),
                        wind=w[42:46].mean(),local=w[46:].mean(),**d))
    table(BAS/'pilot.csv',rows)
    for wt in ('weighted','plain'):
        for j in (0,*steps):
            z=[a for a in rows if a['weight']==wt and a['step']==j]
            print(wt,j,[round(np.mean([a[q] for a in z]),5) for q in ('slots','template','snow','wind','local','basis_kappa')])
if __name__=='__main__':experiment()
