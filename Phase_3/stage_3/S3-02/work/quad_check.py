"""S3-02 deterministic quadrature checks, execution side only; no observations."""
import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS',
            'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

import csv, io, sys, math, warnings
from decimal import Decimal as D, getcontext
from pathlib import Path
import numpy as np
from scipy.integrate import quad, IntegrationWarning
import threadpoolctl as tc
from integrals import evidence

getcontext().prec = 64
ROOT = Path(__file__).resolve().parent
LO,HI = D('.10'),D('.25')
warnings.simplefilter('error', IntegrationWarning)

def check(test, label):
    if not test:
        raise ArithmeticError(label)

def reference(s0,b0,r0):
    """Adaptive integration on d, using a d scale extracted at the maximum.
    Compute geometry and subtract the peak before converting to float64.
    """
    s,b,r = [D.from_float(float(x)) for x in (s0,b0,r0)]
    low,high = [v/(1-r*v) for v in (LO,HI)]
    center = min(high,max(low,b/(s*s))) if s else low
    dp = min(HI,max(LO,center/(1+r*center)))
    def ell(c):
        return c*(b-s*s*c/2)
    e0,e1 = ell(low),ell(high)
    a_ref = max(e0,e1)+((1+max(-abs(e1-e0),D(-180)).exp())/2).ln()
    peak = ell(center)
    g = abs(b-s*s*center)
    scale = min(HI-LO,(1-r*dp)**2/(s+g)) if s+g else HI-LO
    r0,ds,m,hs,ss = map(float,(r,scale,dp,g,s))
    radius = math.inf if ss+hs==0 else 2/(math.hypot(hs,math.sqrt(2)*ss)+hs)
    drop = max(float(peak-e0),float(peak-e1))
    vals,errs = np.zeros(4), np.zeros(4)
    for sign,avail in ((-1,dp-LO),(1,HI-dp)):
        cap = min(256.,float(avail/scale))
        if cap<=0.:
            continue
        knots = [x for x in (1.,4.,12.,32.,96.) if x<cap]
        def kernel(u, k):
            dx = ds*u
            d = m+sign*dx
            dc = dx / ((1.-r0*d)*(1.-r0*m))
            rel = math.exp(-dc*(hs+.5*ss*ss*dc))
            return rel*((1.-r0*d)**-2 if k==3 else d**k)
        for j in range(4):
            y,e = quad(kernel,0.,cap,args=(j,),epsrel=3.e-13,epsabs=1.e-14,
                       points=knots,limit=100)
            vals[j] += y
            errs[j] += e
    b_ref = peak+(D.from_float(vals[3].item())*scale/(high-low)).ln()
    c_ref = peak+(D.from_float(vals[0].item())*scale/(HI-LO)).ln()
    return dict(peak_c=float(center),peak_d=m,peak_log=float(peak),
                drop1_radius_c=radius if math.isfinite(radius) else 'inf',
                tail_cut=int(drop>48),tail_mass_rel_upper=1.44001*math.exp(-48) if drop>48 else 0.,
                reference_quad_est_rel=max(errs/vals),ref_A=float(a_ref),ref_B=float(b_ref),
                ref_C=float(c_ref),ref_mean=vals[1]/vals[0],ref_raw2=vals[2]/vals[0])

def trialset():
    def inside(s,r,d):
        return s**2*d/(1.-r*d)
    return [
        ('invisible',0.,0.,.7),('tiny',1.e-12,-1.e-12,1.),
        ('weak',1.e-5,2.e-5,.4),('near_flat',.001,.003,.8),
        ('short_interval',.004,-3.,.8),('negative',2.,-5.,.4),
        ('moderate',11.,inside(11.,.75,.15),.75),
        ('strong',200.,inside(200.,.8,.19),.8),
        ('exact_low',1000.,100000.,0.),('exact_high',1000.,250000.,0.),
        ('near_low',1000.,inside(1000.,.8,.100001),.8),
        ('near_high',1000.,inside(1000.,.8,.249999),.8),
        ('far_left',1000.,-1.e6,.92),('far_right',1000.,1.e6,.92),
        ('checklist_GL8',1000.,175000.,0.),
        ('needle_middle',1.e6,inside(1.e6,.94,.175),.94),
        ('needle_left',1.e6,-1.e12,1.),('needle_right',1.e6,1.e12,1.),
        ('needle_low',1.e6,1.e11,0.),('needle_high',1.e6,2.5e11,0.),
        ('needle_offset',1.e6,inside(1.e6,.9,.1000001),.9),
        ('identical_strong',200.,inside(200.,.8,.19),.8)]

def run():
    rows = trialset()
    s,b,rho = np.array([v[1:] for v in rows]).T
    A = evidence('A',s,b,rho)[0]
    B = evidence('B',s,b,rho)[0]
    C16,m16,n16 = evidence('C',s,b,rho,16)
    C,m,n = evidence('C',s,b,rho,24)
    C48,m48,n48 = evidence('C',s,b,rho,48)
    checks = []
    for i,(case,u,v,p) in enumerate(rows):
        row=dict(case=case,s=u,b=v,rho=p)
        row.update(reference(u,v,p))
        row.update(log_A=A[i],log_B=B[i],log_C16=C16[i],log_C24=C[i],log_C48=C48[i],
                   C_mean=m[i],C_raw2=n[i],abs_C16_24=abs(C16[i]-C[i]),abs_C24_48=abs(C[i]-C48[i]),
                   abs_mean16_24=abs(m16[i]-m[i]),abs_raw2_16_24=abs(n16[i]-n[i]),
                   abs_mean_ref=abs(m[i]-row['ref_mean']),abs_raw2_ref=abs(n[i]-row['ref_raw2']))
        for name,val in zip('ABC',(A[i],B[i],C[i])):
            ref = row['ref_'+name]
            err = abs(val-ref)
            tol = 1.e-8+1.e-11*abs(ref)
            row['abs_'+name+'_ref']=err
            row['err_over_tol_'+name]=err/tol
            check(err<=tol,case+' '+name+' reference')
        check(row['abs_C16_24']<=1.e-8+1.e-11*abs(C[i]),case+' order gap')
        check(row['abs_mean_ref']<=1.e-11 and row['abs_raw2_ref']<=1.e-11,case+' moments')
        check(m[i]>=.1-1e-13 and m[i]<=.25+1e-13 and n[i]>=m[i]**2-1e-13,case+' support')
        if p==0:
            check(abs(B[i]-C[i])<=1e-8+1e-11*abs(B[i]),case+' uniform limit')
        row.update(GL8_centered='',analytic_centered='',C24_centered='')
        if case=='checklist_GL8':
            x,w = np.polynomial.legendre.leggauss(8)
            gl8 = .5*np.dot(w,np.exp(-.5*(75*x)**2))
            exact = math.sqrt(2*math.pi)*math.erf(75/math.sqrt(2))/150
            integrated = math.exp(C[i]-row['peak_log'])
            row.update(GL8_centered=gl8,analytic_centered=exact,C24_centered=integrated)
            check(gl8/exact<1.e-38 and abs(integrated/exact-1.)<1.e-10,'narrow peak')
        row['status']='PASS'
        checks.append(row)
    check(all(ar[7]==ar[-1] for ar in (A,B,C,m,n)),'identical')
    check(A[0]==B[0]==C[0]==0. and m[0]==.175 and n[0]==.0325,'zero')
    pools = tc.threadpool_info()
    check(pools and all(x['num_threads']==1 for x in pools),'single thread')
    for key in ('abs_C16_24','abs_C24_48','abs_mean_ref','abs_raw2_ref',
                'abs_A_ref','abs_B_ref','abs_C_ref','err_over_tol_C','reference_quad_est_rel'):
        print(key, max((r[key],r['case']) for r in checks))
    print('pool',[(i['internal_api'],i['num_threads']) for i in pools])
    return checks

def main():
    rows = run()
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    p = ROOT/'quadrature.csv'
    raw = buf.getvalue().encode('utf-8-sig')
    if sys.argv[1:]==['--build'] and not p.exists():
        with p.open('xb') as f:
            f.write(raw)
    check(p.read_bytes()==raw,'stored version differs')
    print('PASS',len(rows),'synthetic quadrature checks, no case inputs')

if __name__=='__main__':
    main()
