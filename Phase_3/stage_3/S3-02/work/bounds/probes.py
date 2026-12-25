"""Read-only evaluation cross-check. Standalone, no import of bound.py."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import csv, math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr
from threadpoolctl import threadpool_info

def table(p):
    return list(csv.DictReader(p.read_text(encoding='utf-8-sig').splitlines()))

def check(ok):
    if not ok:
        raise ValueError('probe discrepancy')

B=Path(__file__).resolve().parent
rods=table(B/'necessary.csv')
rows=table(B.parent/'upper.csv')
check(len(rows)==18 and len(rods)==54384)
n=0
for u in rows:
    name=u['layout']
    a=[r for r in rods if r['layout']==name]
    m=int(u['grid'])
    p=float(u['price'])
    method=u['price_rule']
    idx=sorted(range(len(a)),key=lambda i:float(a[i]['s']))
    probes=idx[:1]+[idx[len(a)//2],idx[-1]]+[i for i,r in enumerate(a) if (r['g'],r['rod']) in [('25','472'),('33','3106')]]
    check(len(probes)==len(set(probes))==5)
    with np.load(B/f'{name}_{m}.npz',allow_pickle=False) as trace:
        lo,hi,val=(trace[method+'_'+k] for k in ('z_lo','z_hi','term_upper'))
        budget=1.5*p+math.fsum(val)
        check(abs(budget-float(u['evaluated_sum']))<1e-14 and budget<float(u['upper_outward']))
        check(abs(math.fsum(1./trace['weight_den'])-1.)<1e-14)
        for i in probes:
            r=a[i]
            check((int(r['g']),int(r['rod']))==(trace['g'][i],trace['rod'][i]))
            # Uninflated D from nominal binary64 parameters.
            x=np.arange(1,m+1)
            d=(2*m+3*x)/(20*m)
            D=float(r['s'])*d/(1.-float(r['rho'])*d)
            w=1./(30*int(r['class_n']))
            def ref(D):
                f=lambda z:logsumexp(D*(z-D/2.))-math.log(m*p/w)
                k=1.
                while f(k)<0:
                    k*=2.
                    check(k<2**40)
                return brentq(f,0.,k,xtol=1.e-12)
            z=ref(D)
            zpad=ref(D*(1.+float(u['d_input_rel_pad'])))
            check(lo[i]<=zpad<=hi[i])
            check(w*ndtr(D-z).mean()-p*ndtr(-z)<=val[i]+1e-16)
            if (r['g'],r['rod'])==('33','3106') and m==256:
                print(name,method,'G33/3106 root',round(z,6),'trace',lo[i],hi[i])
            n+=1
check(n==90 and all(a['num_threads']==1 for a in threadpool_info()))
print('PASS',n,'member probes, 18 sums')
