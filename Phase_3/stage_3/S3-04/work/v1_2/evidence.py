"""K3-04 L56, L102-104 and L180. Independent tabulation on submitted columns only."""
import numpy as np
import pandas as pd
from statistics import NormalDist
from math import sqrt
STAR=NormalDist().inv_cdf(.95)+NormalDist().inv_cdf(.8)
SIG=1.25*sqrt(2)
LOAD=('C06','WX','WY','AY','AX')
COUNTS='n low high_U high_S high_both old new stay leave enter neither nonlow new_end_web'.split()

def percentile(y,q):
    s=np.sort(y)
    i,r=divmod((len(s)-1)*int(q),100)
    return s[i]+(s[i+1]-s[i])*(r/100.)

def ranks(y):
    z=np.sort(y)
    left=np.searchsorted(z,y,'left')
    right=np.searchsorted(z,y,'right')
    return left,right-left,(left+1+right)*.5

def g33(h,nom):
    h=h.sort_values('member1').reset_index(drop=True)
    n=len(h)
    assert n==3128 and h.member1.tolist()==list(range(1,n+1))
    y=np.sqrt(sum(h['R_'+k+'_um'].to_numpy()**2 for k in LOAD))
    D=np.hypot(h.R_C06_um,h.R_WX_um)/SIG
    high=percentile(h.U_m_per_N,75)
    low=D<STAR
    chosen=low&(h.U_m_per_N>=high)
    cut=percentile(y,75)
    wy=percentile(h.R_WY_um,75)
    lt,eq,rank=ranks(y)
    rk_nom=ranks(nom['ge/S5'])[2]
    ix=chosen.to_numpy()
    assert np.array_equal(chosen,h.blind_U) and np.array_equal(rank[ix],rk_nom[ix])
    assert np.max(abs(y-h.S5_um))<=1e-6 and np.max(abs(nom['ge/S5']-y))<=1e-6
    assert np.max(abs(rank[ix]/n-h.loc[ix,'rank_S5']))<=1e-12
    rows=pd.DataFrame(dict(g=33,member1=h.member1,member0=h.member0,a1=h.a1,b1=h.b1,D=D,
           U_m_per_N=h.U_m_per_N,U_Q75_m_per_N=high,S5_um=y,S5_Q75_um=cut,n_all=n,
           strictly_lower=lt,equal_including_self=eq,rank_1based=rank,percentile_pct=100*rank/n,
           strict_less_pct=100*lt/n,high_S5=y>=cut,R_WY_um=h.R_WY_um,WY_Q75_um=wy,high_WY=h.R_WY_um>=wy))
    a=rows.loc[ix].sort_values('rank_1based').copy()
    a['middle_of_nine']=a.rank_1based==a.rank_1based.median()
    r=dict(n=n,n_low=int(low.sum()),n_subset=len(a),median_member1=int(a[a.middle_of_nine].member1.item()),
           median_rank=a.rank_1based.median(),median_pct=a.percentile_pct.median(),
           strict_pct=a.strict_less_pct.median(),S5_high=int(a.high_S5.sum()),WY_high=int(a.high_WY.sum()),
           max_S5_delta_rebuilt_um=float(np.max(abs(nom['ge/S5']-y))),
           max_S5_delta_stored_um=float(np.max(abs(y-h.S5_um))),U_Q75_m_per_N=high,S5_Q75_um=cut,WY_Q75_um=wy)
    return a,r

def audit(m,e,t,loads,prior,order):
    assert len(e)==550 and len(t)==55 and len(m)==18128 and len(loads)==50
    assert not e.duplicated(['g','scenario','q']).any() and not t.duplicated(['scenario','q']).any()
    assert not m.duplicated(['g','member1']).any()
    original=e.set_index(['g','scenario','q'])
    agg=t.set_index(['scenario','q'])
    prior_keys=set(zip(prior.scenario,prior.g,prior.member1))
    assert len(prior_keys)==len(prior)
    details=[]; missing=[]; present=set()
    for g in order:
        x=m[m.g==g].reset_index(drop=True)
        r=x[['R_'+k+'_um' for k in LOAD]].to_numpy()
        w=loads[loads.g==g].set_index('load').loc[list(LOAD),'weight_equalF'].to_numpy()
        low=np.hypot(r[:,0],r[:,1])<SIG*STAR
        U=x.U_m_per_N.to_numpy()
        end=(x.role=='web').to_numpy() & x.end_x.to_numpy()
        squared=r*r
        values={**dict(zip(LOAD,r.T)), 'fit2':np.sqrt(squared[:,:2].sum(1)),
                'drop2':np.sqrt(squared[:,2:].sum(1)), 'S5':np.sqrt(squared.sum(1)),
                'max3':r[:,2:].max(1),'max5':r.max(1),'equalF':np.sqrt(squared@w)}
        for name,y in values.items():
            for q in (50,70,75,80,90):
                cu=percentile(U,q)
                cy=percentile(y,q)
                a=U>=cu
                b=y>=cy
                mask=low&b
                expected=[len(x),sum(low),sum(a),sum(b),sum(a&b),sum(low&a),sum(mask),sum(mask&a),
                          sum(low&a&~b),sum(mask&~a),sum(low&~a&~b),sum(~low),sum(mask&end)]
                obs=original.loc[(g,name,q)]
                details.append([g,name,q,*expected,*[abs(v-int(obs[k])) for v,k in zip(expected,COUNTS)]])
                if q!=75:continue
                assert np.array_equal(mask,x['blind_'+name])
                for i in np.flatnonzero(mask):
                    row=x.iloc[i]
                    key=(name,g,int(row.member1))
                    present.add(key)
                    if key in prior_keys:continue
                    assert name=='max3',key
                    missing.append(dict(g=g,member1=int(row.member1),scenario=name,role=row.role,
                        end_x=bool(row.end_x),D=row.D,old=bool(a[i]),score_um=y[i],cut_um=cy,
                        rank=ranks(y)[2][i]/len(y),Zrms_um=None))
    assert prior_keys<=present
    df=pd.DataFrame(details,columns=['g','scenario','q']+COUNTS+['err_'+k for k in COUNTS])
    new=df.groupby(['scenario','q'])[COUNTS].sum()
    assert set(new.index)==set(agg.index)
    out=[]
    for name,q in new.index:
        z=df[(df.scenario==name)&(df.q==q)]
        d=(new.loc[(name,q)]-agg.loc[(name,q),COUNTS]).abs()
        out.append(dict(scenario=name,q=q,graphs=len(z),graph_cells=len(z)*13,
            graph_mismatches=int((z.filter(regex='^err_')!=0).sum().sum()),
            graph_max_abs=int(z.filter(regex='^err_').max().max()),total_cells=len(d),
            total_mismatches=int((d!=0).sum()),total_max_abs=int(d.max())))
    supplement=pd.DataFrame(missing,columns=prior.columns).sort_values(['g','score_um'],ascending=[True,False])
    cv=[]
    for name in sorted(set(new.index.get_level_values('scenario'))):
        n=int(agg.loc[(name,75),'new'])
        orig_n=int((prior.scenario==name).sum())
        added=int((supplement.scenario==name).sum())
        cv.append(dict(scenario=name,actual_q75=n,old_export_rows=orig_n,additional_rows=added,
                coverage='not_requested_in_old_export' if name in ('max3','fit2') else 'included',
                full_key_count=orig_n+added))
        assert orig_n+added==n
    return pd.DataFrame(out),supplement,cv

def cross(m):
    a=m[m.blind_U]
    out=[]
    for name,h,X,Y in [('U99',a,a.blind_WY,a.blind_AY),('projection',m,
                        (m.D>=STAR)&(m.D_Z55<STAR),(m.D>=STAR)&(m.D_XYZ35<STAR))]:
        out.append(dict(group=name,n=len(h),both=int(sum(X&Y)),left_only=int(sum(X&~Y)),
            right_only=int(sum(~X&Y)),neither=int(sum(~X&~Y))))
    ratios={}
    for key,h in [('all',m),('U99',a)]:
        p=h.R_C06_um**2+h.R_WX_um**2
        q=p+h.R_WY_um**2+h.R_AY_um**2+h.R_AX_um**2
        ratios[key]={'n':len(h),'median_pct':100*(p/q).median(),'pooled_pct':100*p.sum()/q.sum()}
    return out,ratios
