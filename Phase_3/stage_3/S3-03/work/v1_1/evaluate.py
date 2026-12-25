"""S3-03 evaluation-side checks only. No use of historical labels or observations."""
import math
import numpy as np
from scipy.integrate import quad

def check(ok,msg):
    if not ok: raise ValueError(msg)

def integral_d(row):
    # Reference in the OTHER coordinate d, using adaptive Gauss-Kronrod.
    # Independent change of variable for B. Explicit break at mode.
    r,s,b=[row[k] for k in ('rho','s','b')]
    c=lambda d:d/(1-r*d)
    mode=min(c(.25),max(c(.10),b/(s*s) if s else c(.10)))
    d0=mode/(1+r*mode)
    peak=mode*b-(s*mode)**2/2
    def fun(d):
        u=c(d)
        prior=(1-r*d)**-2/(c(.25)-c(.10)) if row['method']=='B' else 1/.15
        mass=math.exp(b*u-(s*u)**2/2-peak)*prior
        return mass,mass*u,mass*u*u,mass*d,mass*d*d
    vals=[]
    for i in range(5):
        v,err=quad(lambda x:fun(x)[i],.1,.25,points=[d0] if .1<d0<.25 else None,
                   epsabs=2e-14,epsrel=3e-13,limit=200)
        check(math.isfinite(v) and err<=2.e-11,'quadrature not resolved')
        vals.append(v)
    return [peak+math.log(vals[0])]+[x/vals[0] for x in vals[1:]]

def adjudicate(data,independent):
    results=[]
    def pair(name,v,ref,tol=2e-11):
        diff=abs(v-ref)
        check(diff<=tol,(name,v,ref,diff))
        results.append(dict(item=name,observed=v,reference=ref,abs_diff=diff,tolerance=tol))
    mr=[]
    fields=['logz','c_mean','c_second','d_mean','d_second']
    for row in data['moment_rows']:
        ref=integral_d(row)
        diff=[abs(row[k]-u) for k,u in zip(fields,ref)]
        check(diff[0]<=2e-9 and max(diff[1:])<=2.e-11,(row,diff))
        d1,d2,c1,c2,r=[row[k] for k in ('d_mean','d_second','c_mean','c_second','rho')]
        err=[100*(1-d1/c1),100*(1-d2/c2),100*(1-d1/((1-r*d1)*c1))]
        mr.append(dict(**row,delta_logz=diff[0],max_moment_abs_diff=max(diff[1:]),
              d_as_c_low_pct=err[0],d_second_as_c_second_low_pct=err[1],plugin_low_pct=err[2]))
        if row['method']=='C' and row['case']=='peak':
            old=next(v for v in independent['moment_mismatch_c_vs_d'] if v['rho']==r)
            for i,k in enumerate(['rel_underest_if_using_d_mean_pct','rel_underest_c_second_if_using_d_second_pct','rel_jensen_gap_pct']):
                pair('C rho '+str(r)+' '+k,err[i],old[k])
        if row['method']=='C' and row['case']=='weak':
            old=independent['low_snr_jensen_gap']
            for i,k in enumerate(['rel_underest_d_vs_c_pct','rel_underest_d2_vs_c2_pct','rel_jensen_gap_pct']):
                pair('C weak '+k,err[i],old[k])
    for x in data['cases']:
        name,p=x['case'],x['p']
        ref=None
        if name=='p_sweep':
            ref=next(t for t in independent['scenario1_near_zero_p']['p_sweep'] if t['p_prior']==p)
        elif name=='leader_tie':
            ref=independent['scenario2_top1_tie']['soft_and_projection']
        elif name.startswith('obs_blind_'):
            key='soft_4a_zero_in_service' if name.endswith('blind') else 'soft_4b_active_in_service'
            ref=independent['scenario4_zero_response_rod'][key]
        elif name in ('ratio_2p5','nearly_flat') and p>.99:
            key='case3b_gap_2p5_still_2p46pct_mass' if name=='ratio_2p5' else 'case3a_tiny_gap_1e_8'
            old=independent['scenario3_dispersed_posterior'][key]
            for a,b in [('relative_ratio','gap_w1_over_w2'),('top_given_damage','top1_mass_among_damaged'),
                        ('mean_norm','soft_x_bar_norm'),('sqrt_trace','soft_std_rms')]:
                pair(name+' '+a,x[a],old[b])
        if ref is not None:
            for a,b in [('health','pi_0'),('top_mass','max_pi_i'),('mean_norm','x_bar_norm'),
                        ('trace_cov','var_diag_sum'),('sqrt_trace','std_rms')]:
                pair(name+' '+str(p)+' '+a,x[a],ref[b])
    check(len(mr)==20 and len(results)==71,'evaluation grid')
    return mr,results
