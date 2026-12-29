"""Rank, load independence, condition and true projected residual across 30 development parents."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from physical import *
def main():
    methods=sorted([(a,s) for a,s,_ in basis_methods()])
    nets={s:restore(BAS/f'net_{s}.pt') for s in SEEDS}
    out=[]
    for r in devbook():
        x,ids,keys,y=devget(r);F=x['F'];base,C=basic(x)
        for name,seed in methods:
            d=dict(tag=r['tag'],arm=name,seed=seed)
            sys0=system(x)
            V=build_basis(x,sys0,name,nets.get(seed),d)
            T=np.vstack([F,base,np.zeros_like(F[:1]),F[:1]-1.43*F[2:3]])
            W=ritz(x,T,V,*sys0,diagnostics=d)
            d.update(linear=max(relative(w[-1],w[0]-1.43*w[2]) for w in W),
                     recombine=max(relative(C@w[54:62],w[:30]) for w in W),zero=max(norm(w[-2]) for w in W))
            assert d['rank']==54 and d['condition']<1e10 and d['zero']==0.
            assert max(d['linear'],d['recombine'],d['projected_residual'],d.get('moment_error',0))<1e-8
            out.append(d)
    table(BAS/'diagnostics.csv',out)
    for a in sorted(set(k['arm'] for k in out)):
        print(a,{q:max(v.get(q,0) for v in out if v['arm']==a) for q in ('condition','moment_error','projected_residual','linear','recombine')},flush=True)
if __name__=='__main__':main()
