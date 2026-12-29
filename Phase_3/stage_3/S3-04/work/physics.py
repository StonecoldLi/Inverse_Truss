"""SI, nominal only. Member index is the row of connectivity."""
import numpy as np
import pandas as pd
from scipy.special import ndtri, ndtr
from scipy.stats import rankdata

STAR = ndtri(.95)+ndtri(.80)
SIG = 1.25e-6*np.sqrt(2)
QSET = (50,70,75,80,90)
LOADS = ('C06','WX','WY','AY','AX')
KEYS = 'xyz_m connectivity free fixed E_Pa area_m2 length_m rho member_role force N'.split()
def div(a,b):
    return np.divide(a,b,where=b!=0,out=np.zeros_like(a,dtype=float))

def masks(x,z):
    f=x['free']
    assert np.all(np.diff(f)>0) and np.array_equal(np.sort(z),np.flatnonzero(f%3==2))
    assert np.array_equal(np.sort(np.r_[f,x['fixed']]),np.arange(3*len(x['xyz_m'])))
    t=f[z,None]-np.arange(2,-1,-1)
    p=np.searchsorted(f,t)
    assert np.array_equal(f[p],t)
    return z[:(55*len(z)+99)//100], p[:(35*len(z)+99)//100].ravel()

def base(g,x,V,F,z,a,b):
    k=x['E_Pa']*x['area_m2']/x['length_m']
    nn=len(k)
    assert V.shape==(len(x['free']),nn)
    ids=np.arange(nn)
    r=x['rho']
    assert np.all(k>0) and np.all((r>=-1e-10)&(r<=1+1e-8))
    s=.10/(1-.10*r)
    v=np.linalg.norm(V,axis=0)
    U=k*s*v**2
    N=k[:,None]*(V.T@F)
    err=np.max(abs(N[:,:2]-x['N']))
    assert err<1e-7*np.max(abs(x['N'])),(g,err)
    force=np.linalg.norm(N[:,:2],axis=1)
    act=div(force,k*v)
    slope=v*force/SIG
    D=s*slope
    assert np.allclose(D,U*act/SIG,atol=1e-10,rtol=1e-11) and np.isfinite(D).all()
    out=dict(g=g,member0=ids,member1=ids+1,role=x['member_role'],length_m=x['length_m'],
             area_m2=x['area_m2'],k_N_per_m=k,rho=r,c10=s,v_m_per_N=v,U_m_per_N=U,
             U_over_median=U/np.median(U),fit_axial_N=force,excitation_N=act,
             required_excitation_N=np.where(U>0,div(np.full(nn,STAR*SIG),U),np.nan),
             excitation_fraction=act/np.linalg.norm(F[:,:2]),s=slope,D=D,low=D<STAR,
             D25=slope*.25/(1-.25*r),power_cap=ndtr(D-ndtri(.95)),zero_v=v==0,zero_fit=force==0)
    for name,sel in [('full',None),('Z55',a),('XYZ35',b)]:
        p=(v>0).astype(float) if sel is None else div(np.linalg.norm(V[sel,:],axis=0),v)
        h=p*slope
        d=div(np.full(nn,STAR),h+r*STAR)
        d[h==0]=np.nan
        out['ret_'+name]=p
        out['D_'+name]=p*D
        out['dnec_'+name]=d
        out['domain_'+name]=np.select([h==0,d>.25,d<=.1],['zero','above25','at_or_below10'],'within')
        out['cause_'+name]=np.select([v==0,force==0,p==0,D<STAR,p*D<STAR],
                    ['zero_v','zero_fit','zero_measure','fit_low','projection_low'],'passes_necessary')
    out['blind_U']=(D<STAR)&(U>=np.quantile(U,.75))
    return pd.DataFrame(out),N,dict(g=g,n=nn,nfree=len(V),nZ=len(z),pZ55=len(a),
                    pXYZ35=len(b)//3,force_max_abs_N=err,zero_v=int(sum(v==0)),zero_fit=int(sum(force==0)))

def counts(m,fam,exposed):
    rows=[]
    for role in ['all','web','lower_chord','upper_chord']+(['end_web','inner_web'] if 'end_x' in m else []):
        h=m if role=='all' else m[(m.role=='web')&(m.end_x==(role=='end_web'))] if role.endswith('_web') else m[m.role==role]
        row=dict(g=m.g.iat[0],family=fam,design_exposed=exposed,group=role,n=len(h),
                 low=int(h.low.sum()),below25=int((h.D25<STAR).sum()),zero=int((h.s==0).sum()))
        for label in ['Z55','XYZ35']:
            row['low_'+label]=int((h['D_'+label]<STAR).sum())
            row['lost_'+label]=int(((~h.low)&(h['D_'+label]<STAR)).sum())
            row['zero_'+label]=int((h['D_'+label]==0).sum())
        for q in QSET:
            row['both'+str(q)]=int((h.low&(h.U_m_per_N>=m.U_m_per_N.quantile(q/100))).sum())
        rows.append(row)
    return rows

def scenarios(m,N,V,F,z):
    """Record per-load L2 response, Z RMS and all scenario scores. Same D for every comparison."""
    s=m.c10.values
    v=m.v_m_per_N.values
    R=(1e6*s*v)[:,None]*abs(N)
    Z=(1e6*s*np.linalg.norm(V[z],axis=0)/np.sqrt(len(z)))[:,None]*abs(N)
    forces=np.linalg.norm(F,axis=0)
    assert np.all(forces>0)
    details={}
    for j,name in enumerate(LOADS):
        details['N_'+name]=N[:,j]
        details['R_'+name+'_um']=R[:,j]
        details['Zrms_'+name+'_um']=Z[:,j]
    norm=lambda y:np.linalg.norm(y,axis=1)
    scores=dict(S5=norm(R),max5=R.max(1),drop2=norm(R[:,2:]),max3=R[:,2:].max(1),
                equalF=norm(R*(forces[1]/forces)),fit2=norm(R[:,:2]))
    scores.update(dict(zip(LOADS,R.T)))
    U=m.U_m_per_N.values
    l=m.low.values
    rank=rankdata(U)/len(U)
    details['rank_U']=rank
    details['max_load']=np.asarray(LOADS)[R.argmax(1)]
    details['n_max_ties']=(R==R.max(1)[:,None]).sum(axis=1)
    details['S5_sq_um2']=np.sum(R**2,axis=1)
    assert np.allclose(scores['fit2'],m.D*SIG*1e6)
    rows=[]
    for key,y in scores.items():
        r=rankdata(y)/len(y)
        details[key+'_um']=y
        details['rank_'+key]=r
        details['blind_'+key]=l&(y>=np.quantile(y,.75))
        for q in QSET:
            a,b=np.quantile(U,q/100),np.quantile(y,q/100)
            ua,ub=U>=a,y>=b
            old=l&ua
            new=l&ub
            rows.append(dict(g=m.g.iat[0],scenario=key,q=q,n=len(y),low=l.sum(),
                cut_U_m_per_N=a,cut_S_um=b,high_U=ua.sum(),high_S=ub.sum(),high_both=(ua&ub).sum(),
                old=old.sum(),new=new.sum(),stay=(old&new).sum(),leave=(old&~new).sum(),
                enter=(~old&new).sum(),neither=(l&~old&~new).sum(),nonlow=(~l).sum(),
                new_end_web=(new&m.end_x.values&(m.role.values=='web')).sum(),
                rank_rho=np.corrcoef(rank,r)[0,1],old_rank_shift_med=np.median((r-rank)[old]) if old.any() else np.nan,
                low_peak_um=y[l].max() if l.any() else np.nan,
                low_peak_member1=int(np.argmax(np.where(l,y,-1)))+1 if l.any() else None))
    return pd.concat([m,pd.DataFrame(details)],axis=1),rows
