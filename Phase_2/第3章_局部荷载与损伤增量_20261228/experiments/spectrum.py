"""Inspect the actual floating-point polynomial, and compare training-matched Chebyshev iteration.
For the chosen 24 terms, prove positivity of p and 2-(1-x)p on the interval by exact Bernstein coefficients.
The proofs refer to the stored coefficients and exact arithmetic on the recurrence, not to floating-point FE data.
"""
from common import *
from fractions import Fraction as Fr
from math import comb
from numpy.polynomial import Chebyshev as Ch
def cheb_weights(n,a):
    # eigenvalue lambda in [a,2]; polynomial variable theta=1-lambda
    k=np.arange(n)
    x=np.cos(np.pi*(k+.5)/n)
    e=np.cos(n*np.arccos(np.clip((2*x+a)/(2-a),-1.,1.)))
    v=(2*x+a)/(2-a)
    e[v>1]=np.cosh(n*np.arccosh(v[v>1]))
    y=(1-e/np.cosh(n*np.arccosh((2+a)/(2-a))))/(1-x)
    w=np.polynomial.chebyshev.chebvander(x,n-1).T@y*2/n
    w[0]*=.5;return w
def control(moms,n):
    grid=np.geomspace(1.e-5,.5,501)
    W=np.array([cheb_weights(n,a) for a in grid])
    loss=((W@moms[:n,:n])*W).sum(1)-2*W@moms[:n,-1]+moms[-1,-1]
    j=loss.argmin()
    return dict(a=grid[j],n=n,weights=W[j],loss=loss[j],extent=[1.e-5,.5,501])
def monomial(co):
    # Exact basis recurrence in theta.
    M=len(co)
    t0=[Fr(1)]+[Fr(0)]*M;t1=[Fr(0),Fr(1)]+[Fr(0)]*(M-1)
    p=[Fr(0)]*(M+1)
    for a in co:
        for j in range(M+1):p[j]+=Fr(float(a))*t0[j]
        t0,t1=t1,[2*u-v for u,v in zip([Fr(0)]+t1[:-1],t0)]
    return p
def bern(p,l,r):
    n=len(p)-1
    # Expansion of p(l+(r-l)s) in monomials and then degree n Bernstein polynomials.
    h=[sum(p[k]*comb(k,j)*l**(k-j) for k in range(j,n+1))*(r-l)**j for j in range(n+1)]
    return [sum(h[j]*Fr(comb(i,j),comb(n,j)) for j in range(i+1)) for i in range(n+1)]
def certificate(c,parts=32):
    p=monomial(c)
    q=[(2 if j==0 else 0)-v+(p[j-1] if j else 0) for j,v in enumerate(p)]
    cert=[]
    for i in range(parts):
        l=Fr(-1)+Fr(i*2,parts);r=l+Fr(2,parts)
        a,b=bern(p,l,r),bern(q,l,r)
        cert.append(dict(lo=float(l),hi=float(r),min_p=float(min(a)),max_p=float(max(a)),
                     min_2_minus_product=float(min(b)),positive=int(min(a)>0 and min(b)>0)))
    return cert
def run(out,fit,sel):
    assert_fresh(out)
    s=jread(sel)
    assert s['n']==24 and sha(fit/'filters.json')==s['fit_sha']
    data=jread(fit/'filters.json')['Aug']
    H=load(fit/'moments.npz')['Aug'].mean(0)
    w=control(H,s['n']);dump(out/'chebyshev.json',w)
    print('classical lower',w['a'],w['loss'])
    score=[]
    for n,d in data.items():
        p=Ch(d['weights']);q=1-Ch([1.,-1.])*p
        eta=np.linspace(-1.,1.,10001)
        stats=dict(n=n,min_p=min(p(eta)),max_p=max(p(eta)),min_q=min(q(eta)),max_q=max(q(eta)))
        for a in [.0001,.001,.005,.01,.02,.05,.1,.2,1.,1.8,2.]:
            stats['resid_'+str(a)]=q(1-a)
        score.append(stats)
    table(out/'sampled.csv',score)
    cert=certificate(data[str(s['n'])]['weights'])
    table(out/'bernstein.csv',cert)
    assert all(q['positive'] for q in cert)
    print('Certified',len(cert),min(col(cert,'min_p')),min(col(cert,'min_2_minus_product')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fit',type=Path,default=RES/'fit')
    p.add_argument('--selection',type=Path,default=RES/'selection/selected.json')
    a=p.parse_args()
    run(a.out,a.fit,a.selection)
