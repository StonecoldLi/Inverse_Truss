"""Post-score, per selected member. HPD for uniform d, ET for both priors, and a known-member pivot."""
from driver import *
from core import *
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm
from functools import lru_cache
def solve(t,y,rho):
    a=t@t;b=t@y
    upper=1./(1.25-rho)
    if a<=1.e-30:return (.02,.78),(.0,.76),(.0,.8),(.0,.8),0.,0.
    mode=np.clip(b/a,0,upper)
    slope=b-a*mode
    span=112./max(np.sqrt(slope**2+112.*a)+abs(slope),1.e-200)
    # Relative coordinates around the likelihood maximum, in c.
    L=max(-mode,-span);U=min(upper-mode,span)
    def d(off):
        if off<=-mode:return 0.
        if off>=upper-mode:return .8
        return (off+mode)/(1.+rho*(off+mode))
    def integ(w,mix,order=64):
        if w==0:return 0.
        u,wt=rules[order]
        v=w*u;jac=1.+rho*(v+mode)
        z=np.exp(v*(slope-.5*a*v))/(jac*jac)
        if mix:z*=density((v+mode)/jac,'M')
        return float(w*(z@wt))
    def fc(mix):
        left=integ(L,mix);total=integ(U,mix)-left
        cdf=lambda z:(integ(z,mix)-left)/total
        et=tuple(brentq(lambda z:cdf(z)-p,L,U,xtol=2.e-15,rtol=1.e-14) for p in (.025,.975))
        return et,cdf
    et,cdf=fc(False);mixet,_=fc(True)
    # For uniform PRIOR IN d, equal density means equal likelihood,
    # i.e., equal log-likelihood drop from the constrained mode. No Jacobian in that comparison.
    def offsets(drop):
        if drop==0:return (0.,0.)
        u=np.sqrt(slope*slope+2*a*drop)
        if slope<=0:l=L if mode==0 else max(L,(slope-u)/a)
        else:l=max(L,-2.*drop/(u+slope))
        if slope>=0:h=U if mode==upper else min(U,(slope+u)/a)
        else:h=min(U,2.*drop/(u-slope))
        return l,h
    def err(drop):
        lo,hi=offsets(drop)
        return cdf(hi)-cdf(lo)-.95
    q=max(-L*(slope-.5*a*L),-U*(slope-.5*a*U))
    opt=brentq(err,0.,q,xtol=1.e-14,rtol=1.e-14)
    lo,hi=offsets(opt)
    # Recheck in d itself. Split and center the integration at the analytic mode.
    def independent(l,h):
        def kernel(x):
            v=x/(1.-rho*x)-mode
            return np.exp(v*(slope-.5*a*v))
        if h<=l:return 0.
        def integrate(a,b):
            return 0. if b<=a else quad(kernel,a,b,epsabs=1e-15,epsrel=1e-10,limit=250)[0]
        return integrate(d(l),min(d(h),d(0)))+integrate(max(d(l),d(0)),d(h))
    total=independent(L,U)
    mass=independent(lo,hi)/total
    error=abs(mass-.95)
    assert error<2e-7,(error,t.shape)
    def ci(c):
        if c>=upper:return .8
        if c<=0:return 0.
        return c/(1.+rho*c)
    k=norm.ppf(.975)/np.sqrt(a)
    le=b/a-k;ri=b/a+k
    pivot=(ci(le),ci(ri)) if le<=upper and ri>=0 else (np.nan,np.nan)
    return (d(et[0]),d(et[1])),(d(lo),d(hi)),(d(mixet[0]),d(mixet[1])),pivot,error,float(opt)
def main():
    src=obj('evaluation/receipt.json');assert sha('evaluation/cases.csv')==src['outputs']['cases']
    recs=[];summary=[];states={};checks=0;worst=0.;worst_cdf=0.
    cache={}
    new=lambda:read('evaluation/cases.csv')
    for stream,srcname in [(read(pin_b('eval/cases.csv')),'frozen'),(new(),'new')]:
        for r in stream:
            if r['pool']!='dev' or r['scope'] not in ('primary','strong'):continue
            if r['method'] not in ('A0','P10','C10','U3','M3','UAll','Role3','M10','R3','R10'):continue
            g=r['g'];j=int(r['row'])
            item={k:r[k] for k in ('g','row','noise','scope','method','seed','first','member')}
            item.update(d=float(r['d']),hit=int(r['hit']),issued=int(r['issued']),alarm=int(r['alarm']))
            if item['issued']:
                if g not in cache:
                    x=graph(g);cache[g]=x,load_y(g,x),{s:k for k,s in enumerate(x['member_ids'])}
                x,v,ids=cache[g]
                i=ids[r['first']]
                key=(g,j,i)
                if key not in states:
                    y,sc=obs(v,j);t=(x['T'][i]/sc).ravel()
                    states[key]=solve(t,y,float(x['rho'][i]))
                et,hpd,met,pivot,err,ll=states[key]
                if srcname=='frozen':
                    worst=max(worst,abs(et[0]-float(r['lo'])),abs(et[1]-float(r['hi'])))
                    checks+=1
                worst_cdf=max(worst_cdf,err)
                item.update(hpd_mass_err=err,logdrop=ll)
                for lab,(lo,hi) in zip(('ET_U','HPD_U','ET_M','pivot'),(et,hpd,met,pivot)):
                    item[lab+'_lo']=lo;item[lab+'_hi']=hi
                    item[lab+'_width']=hi-lo
                    item[lab+'_covered']=int(item['hit'] and lo<=item['d']<=hi)
            recs.append(item)
    assert worst<1e-7
    df=pd.DataFrame(recs)
    assert len(df)==(1+1+3+5+3+3)*1440,len(df)
    for (m,s,noise,amp),z in df.groupby(['method','seed','noise','d']):
        h=z[z.hit==1]
        assert len(z)==180
        for lab in ('ET_U','HPD_U','ET_M','pivot'):
            covered=h[lab+'_covered'].sum()
            summary.append(dict(method=m,seed=s,noise=noise,d=amp,interval=lab,n=len(z),issued=int(z.issued.sum()),
                correct=len(h),covered=int(covered),conditional=covered/len(h) if len(h) else '',
                e2e=covered/len(z),mean_width_hit=h[lab+'_width'].mean(),median_width_hit=h[lab+'_width'].median(),
                mean_width_issued=z[lab+'_width'].mean(),empty=int(len(h)-h[lab+'_width'].count()),
                upper_endpoint_hit=int((h[lab+'_hi']==.80).sum())))
    table('posterior/by_rate.csv',summary)
    put('posterior/cases.csv',df.to_csv(index=False,float_format='%.17g').encode('utf-8-sig'))
    v=dict(n=len(recs),states=len(states),checked_et=checks,max_abs_et_diff=worst,max_mass_err=worst_cdf,
           receipt=sha('evaluation/receipt.json'),source=code('intervals.py run.py core.py'))
    print(v)
    dump('posterior/receipt.json',v)
    return v
