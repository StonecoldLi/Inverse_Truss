"""Two fixed tests on one known rod. No fitted parameters, labels or per-state thresholds in the decision function."""
from statistics import NormalDist
index=[(d,r) for r in abs_bow for d in grid]
def extremes(m,eta,coef,sub,offsets):
    out=[]
    guard=errors()
    scale=max(guard[3:6])+abs(coef)*guard[0]
    # Form the statistic *before* enclosing the joint stiffness. Preserve force balance within each load.
    for (ld,d,r),group in sub.items():
        o=offsets[m,r]
        low=math.inf;high=-math.inf;yl=math.inf;yh=-math.inf
        angles=set()
        for v in group:
            if abs(v['factor']-1)>eta+1e-8:continue
            angles.add(v['alpha'])
            a=v['center_ue'];f=v['flex_ue'];add=coef*v['dx_mm']
            def phi(t):return (a+o*f*t)/(1-o*o*t)
            axial=[(phi(0)+phi(1))/2,phi(.5)]
            pad=max(v['grid_plus_ue'],v['grid_minus_ue'])*(1+abs(o))/(1-abs(o))+abs(coef)*v['grid_dx_mm']+scale
            low=min(low,min(axial)+add-pad);high=max(high,max(axial)+add+pad)
            yl=min(yl,v['mid_mm']-v['grid_mid_mm']-guard[2]);yh=max(yh,v['mid_mm']+v['grid_mid_mm']+guard[2])
        assert len(angles)==(15 if mode=='balance' and m==322 and eta<=.01 else 3)
        out.append(dict(load=ld,d=d,bow=r,lo=low,hi=high,ylo=yl,yhi=yh,n_alpha=len(angles)))
    a={(q['load'],q['d'],q['bow']):q for q in out}
    vals=[]
    for d,r in index:
        u=a['C06',d,r];v=a['WX',d,r]
        vals.append(dict(d=d,bow=r,low=v['lo']-u['hi'],high=v['hi']-u['lo'],ylo=u['ylo'],yhi=u['yhi'],n_alpha=u['n_alpha']))
    return vals
def limits(t,coefficient,sd,drift,dep,ref):
    straight=max(v['yhi'] for v in t if not v['bow'])
    curved=min(v['ylo'] for v in t if v['bow'])
    un=max((v for v in t if v['d']==0.),key=lambda v:v['high'])
    soft=min((v for v in t if v['d']!=0.),key=lambda v:v['low'])
    extradrift=drift*(1+abs(coefficient)*.002)
    hi=un['high']+extradrift;lo=soft['low']-extradrift
    # Within-frame four-film equicorrelation, plus independent end displacement or worst-aligned errors.
    s1=sd*2.5*math.sqrt(1+.30*drift)
    s2=sd*.02*abs(coefficient)
    single=math.hypot(s1,s2) if dep=='independent' else s1+s2
    std=single*(math.sqrt(2) if ref=='shared' else 2.)
    return dict(upper_E0=hi,lower_damaged=lo,limit_E0_bow=un['bow'],limit_soft_bow=soft['bow'],limit_soft_d=soft['d'],
        signal_gap=lo-hi,mid_ue=(hi+lo)/2 if lo>hi else '',straight_yhi=straight,bow_ylo=curved,mid_y_mm=(curved+straight)/2,
        contrast_sd=std)
def main():
    offsets,data=db()
    extra=rows('joint_extra.csv')+rows('midpoint.csv')
    more=defaultdict(list)
    for v in extra:
        assert v['valid']=='1'
        more[v['load'],float(v['d']),float(v['abs_bow'])].append({k:float(y) for k,y in v.items() if k not in ['scheme','shear','load']})
    limits_rows=[];detail=[];cost=[];physical=[]
    for m in specs:
        c=1000*float(env[m]['env'])/(float(specs[m]['E'])*float(specs[m]['A']))
        for eta in [0,.01,.02]:
            sub=defaultdict(list)
            for (rod,ld,q),block in data.items():
                if rod==m and ld in ('C06','WX') and q[0]=='coupled':
                    for (d,r),v in block.items():sub[ld,d,r].append(v)
            if m==322 and eta<=.01:
                for key,v in more.items():sub[key].extend(v)
            assert len(sub)==36
            for (ld,d,r),vv in sub.items():
                for v in vv:
                    if abs(v['factor']-1)>eta+1e-8:continue
                    delta=v['mean_ue']+c*v['dx_mm']-v['drive_N']*1e6/(float(specs[m]['E'])*float(specs[m]['A']))-d*v['mean_ue']
                    physical.append(dict(member=m,eta=eta,load=ld,d=d,bow=r,alpha=v['alpha'],kappa=v['kappa'],factor=v['factor'],
                        departure_from_axial_identity_ue=delta))
            for factor in ([0.,.8,1.,1.2] if m==322 else [0.,1.]):
                coef=c*factor
                key=dict(member=m,eta=eta,multiplier=factor,coefficient=coef)
                t=extremes(m,eta,coef,sub,offsets)
                detail.extend([dict(**key,**v) for v in t])
                for sd,drift,dep,ref in itertools.product([1,2],[0,1],['independent','worst'],['shared','fresh']):
                    b=limits(t,coef,sd,drift,dep,ref)
                    for z in [2.,NormalDist().inv_cdf(.995),3.]:
                        delta=b['signal_gap']
                        gap=b['bow_ylo']-b['straight_yhi']-2*math.sqrt(2)*.05*sd*z
                        n=math.floor((2*z*b['contrast_sd']/delta)**2)+1 if delta>0 and gap>0 else None
                        per_cycle=(4+int(coef>0))*(3 if ref=='shared' else 4)
                        work=n*per_cycle+2 if n else ''
                        margin=delta-2*z*b['contrast_sd']/math.sqrt(n) if n else ''
                        if n:assert margin>0 and (n==1 or delta-2*z*b['contrast_sd']/math.sqrt(n-1)<=0)
                        rec=dict(**key,noise=sd,drift=drift,corr=.1*drift,dependence=dep,reference=ref,z=z,**b,
                            position_gap_mm=gap,cycles=n or '',reads_per_cycle=per_cycle,total_reads=work,margin_at_n_ue=margin)
                        limits_rows.append(rec)
                        if m==322 and eta==.01 and factor in (0,1) and drift and ref=='shared' and dep=='independent':
                            for j in [1,2,3,4,5,6,8,10,12,16,24,32]:
                                space=delta-2*z*b['contrast_sd']/math.sqrt(j)
                                cost.append(dict(noise=sd,z=z,multiplier=factor,cycles=j,reads=j*per_cycle+2,
                                                 margin_ue=space,position_gap_mm=gap,passes=int(space>0 and gap>0)))
    table('balance_limits.csv',limits_rows);table('balance_boxes.csv',detail)
    table('balance_cost.csv',cost);table('balance_departure.csv',physical)
    print('max departure',max(abs(v['departure_from_axial_identity_ue']) for v in physical))
    for r in limits_rows:
        if r['eta']==.01 and r['reference']=='shared' and r['drift']==1 and r['dependence']=='independent' and r['z']!=3:
            print(r['member'],r['multiplier'],r['noise'],round(r['z'],3),round(r['signal_gap'],3),r['cycles'],r['total_reads'])
