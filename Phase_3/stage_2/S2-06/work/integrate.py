"""S2-06 development evidence. python -B integrate.py --pilot, then python -B integrate.py"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import sys,numpy as np,pandas as pd,csv,hashlib,json,psutil,time,threadpoolctl
from scipy.special import ndtr
from scipy.optimize import brentq
from collections import defaultdict
R=Path(__file__).resolve().parent;S=R.parents[1];P=S.parent;A=P/'stage_1'
W1,W2,W3,W4,W5=[S/('S2-%02d'%j)/'work' for j in range(1,6)];D=W3.parent/'work_v1_1_0'
pilot='--pilot' in sys.argv;ags=range(25,26 if pilot else 55)
start=time.perf_counter();inputs={};outputs=[];margin=1.e-8
def check():
    np.eye(2)@np.eye(2);a=threadpoolctl.threadpool_info()
    assert any(o['user_api']=='blas' for o in a) and all(o['num_threads']==1 for o in a)
    return a
stats=dict(before=check(),python=sys.version,numpy=np.__version__,pandas=pd.__version__)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def src(path):
    if path not in inputs:inputs[path]=sha(path)
    return path
def csvin(path,**kw):return pd.read_csv(src(path),encoding='utf-8-sig',**kw)
def load(path):
    with np.load(src(path),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def save(file,ls):
    if pilot:return
    f=R/file;pd.DataFrame(ls).to_csv(f,index=False,encoding='utf-8-sig',float_format='%.14g')
    outputs.append(f)
def cap(D,w,allow):
    """Dual price for Gaussian detection events with probability mass <= allow.
    Two copies of the same event may use distinct tests in this relaxation.
    No estimated method performance or training data enter this certificate.
    """
    D=np.maximum(1.e-9,np.asarray(D).reshape(-1))
    w=np.array(w).reshape(-1)
    assert len(w)==len(D) and min(w)>0 and abs(w.sum()-1)<1.e-10
    lw=np.log(w)
    def residual(u):return ndtr(-.5*D-(u-lw)/D).sum()-allow
    left,right=lw.min()-44.,lw.max()+44.
    while residual(left)<0:left*=2
    u=brentq(residual,left,right,xtol=1e-13)
    z=.5*D+(u-lw)/D
    v=np.exp(u);q=ndtr(-z)
    value=v*allow+np.maximum(0.,w*ndtr(D-z)-v*q).sum()
    vcheck=np.clip(q*min(1.,allow/max(1.e-99,q.sum())),0,1)
    assert vcheck.sum()<=allow+1e-8
    return min(float(value)+margin,1.),float(v),float(q.sum()-allow)
def graddist(G,N,rho,slots,sigma):
    # mm/N response, axial force in N. Independent differences of paired frames.
    energy=np.einsum('ij,ij,jl,il->i',G[:,slots],G[:,slots],.5/sigma**2,N*N,optimize=True)
    return np.sqrt(np.maximum(0,energy))[:,None]*np.array([.1,.25])/(1.-rho[:,None]*np.array([.1,.25]))
def sheets():
    for i in range(1,6):
        root=S/('S2-%02d'%i)
        for d,fn in [('key','decision.md'),('review','review.md')]:
            src(root/d/fn)
            if i<5:src(root/d/('v1_1_0' if i==3 else 'delta_20261225')/fn)
    src(R/'plan.md');src(R/'precision_plan.md')
    scorer=pd.concat([csvin(w/'scored.csv') for w in [W3,D]],ignore_index=True)
    cost=pd.concat([csvin(w/'cost.csv') for w in [W3,D]],ignore_index=True,sort=False)
    cost=cost[cost.g.isin(ags)].copy()
    cost['status']=cost.status.fillna('ok')
    cost['repeats']=cost.repeats.fillna(1)
    cost['install_hours']=None;cost['currency_cost']=None
    save('graph_cost.csv',cost[['g','cfg','noise','rate','arm','ref','alias','nZ','target_p','stations','components','X','Y','Z','repeats','frames','scalars','median_ms','p95_ms','install_hours','currency_cost','status','reason']])
    ll=pd.concat([csvin(w/'layout.csv',usecols=['g','cfg','slot0','sigma_C06_mm','sigma_WX_mm']) for w in (W3,D)])
    lay={(g,c):x for (g,c),x in ll[ll.g.isin(ags)].groupby(['g','cfg'])}
    labels=csvin(W3/'labels.csv');labels=labels[labels.scope=='primary'].copy()
    score=scorer[scorer.g.isin(ags)&(scorer.scope=='primary')].merge(labels[['g','j','member']],on=['g','j'],validate='many_to_one')
    health=scorer[scorer.g.isin(ags)&(scorer.scope=='healthy')].groupby(['cfg','g']).alarm.sum().to_dict()
    assert len(score)==78*len(ags)*12
    distance={};full=defaultdict(list);hc=[]
    for g in ags:
        X=load(A/'T03-A'/'registry'/('%d.npz'%g))
        op=load(W3/'artifacts'/('pilot' if g in (35,44,53) else 'design')/('g%d'%g)/'operator.npz')
        G,N=op['G'],op['N'];rho=X['rho'];free=X['free'];z=free%3==2;tri=np.isin(free//3,free[z]//3)
        ids={int(a):j for j,a in enumerate(X['member_ids'])}
        sample=np.array(sorted({int(a) for a in labels[labels.g==g].member}));js=np.array([ids[id0] for id0 in sample])
        assert len(sample)==6
        for name in cost.loc[(cost.g==g)&(cost.status=='ok'),'cfg']:
            t=lay[g,name]
            ds=graddist(G[js],N[js],rho[js],t.slot0.values,t[['sigma_C06_mm','sigma_WX_mm']].values)
            for id0,d1 in zip(sample,ds):
                for d,v in zip([.1,.25],d1):distance[g,name,id0,d]=v
        roles=X['member_role'];counts={k:sum(roles==k) for k in np.unique(roles)}
        weights=np.repeat([1/(len(ags)*3*counts[k]*2) for k in roles],2)
        for group,mask in [('Z',z),('siteXYZ',tri),('allXYZ',np.ones(len(free),bool))]:
            for noise,sd in [('main',op['sigma']),('fixed',np.full_like(op['sigma'],.01))]:
                k0=group+'_'+noise
                dist=graddist(G,N,rho,np.where(mask)[0],sd[mask]).ravel()
                full[k0].append((dist,weights))
                hc.append(dict(g=g,condition=k0,members=len(rho),states=len(dist),channels=sum(mask),scalars=4*sum(mask),median_D=np.median(dist),p10_D=np.quantile(dist,.1),p90_D=np.quantile(dist,.9)))
    save('full_by_graph.csv',hc)
    score['D']=[distance[t.g,t.cfg,t.member,t.d] for t in score.itertuples()]
    save('state_keys.csv',score[['g','j','cfg','family','scale','role','member','d','min_kN','D','pre_hit','alarm','top_hit','unique_hit','published','failed','l1']])
    stats['distance_s']=time.perf_counter()-start
    return score,health,cost,full
def certs(full):
    report=[];n=len(ags)
    for k,a in full.items():
        D,w=[np.concatenate(v) for v in zip(*a)]
        assert len(D)==len(w)
        def f(x):return cap(D*np.sqrt(x),w,2*3*.05*n)
        def row(kn,r):
            u,v,q=f(r)
            report.append(dict(population='family_of_rods_balanced_full',condition=k,check=kn,graphs=n,states=len(D),variance_gain=r,
                  SNR_gain=np.sqrt(r),upper=u,lambda_dual=v,budget_slack_signed=q,numerical_guard=margin))
            return u
        base=row('one',1)
        if pilot:continue
        row('shared_health_limit',2)
        low,high=1,2
        while high<=1048576 and f(high)[0]<.8:low=high;high*=2
        assert high<=1048576 and base<.8
        while high-low>1:
            mid=(low+high)//2
            if f(mid)[0]<.8:low=mid
            else:high=mid
        assert row('excluded_through',low)<.8 and row('first_not_excluded',high)>=.8
        print(k,base,'first nonexclusion',high,flush=True)
    save('full_bounds.csv',report)
    if not pilot:
        hist=csvin(A/'Stage1_Framework/envelope/comparison.csv')
        for c,h in [('Z_main','geo100'),('Z_fixed','full_fix01')]:
            u=next(v['upper'] for v in report if v['condition']==c and v['check']=='one')
            ref=float(hist.loc[hist.condition==h,'relaxed'].values[0]);assert abs(u-ref)<1.e-6,(u,ref)
def slices():
    yield 'all','all'
    for k in ['C1','C2','F1']:yield 'family',k
    for r in ['upper_chord','lower_chord','web']:
        yield 'role',r
        for k in ['C1','C2','F1']:yield 'family_role',k+'|'+r
    for i in range(1,6):yield 'scale','S'+str(i)
    yield 'design','exclude35_45'
    yield 'force','lt1kN'
def subset(s,t,v):
    if t=='all':return s
    if t in ('family','role','scale'):return s[s[t]==v]
    if t=='design':return s[~s.g.isin([35,45])]
    if t=='force':return s[s.min_kN<1.]
    c,r=v.split('|')
    return s[(s.family==c)&(s.role==r)]
def cells(s,health,cost):
    cells=[];cache={}
    for cfg,t in s.groupby('cfg'):
        bill=cost[cost.cfg==cfg].set_index('g')
        for level,part in slices():
            d=subset(t,level,part)
            if d.empty:continue
            group=d.groupby('g');idx=sorted(d.g.unique());n=len(idx)
            c=bill.loc[idx];fp=np.array([health[cfg,g] for g in idx])
            mat=group[['top_hit','alarm','pre_hit','unique_hit','failed','refusal','published','l1']].sum()
            totals=mat.sum();den=group.size().values
            if n not in cache:
                r=np.random.default_rng(2026122504);draw=r.integers(n,size=(10000,n))
                cache[n]=np.stack([(draw==j).sum(1) for j in range(n)],axis=1).astype(float)
            mult=cache[n]
            tr=totals.top_hit/len(d);fr=fp.sum()/(12*n)
            tl,th=np.percentile((mult@mat.top_hit.values)/(mult@den),[2.5,97.5])
            fl,fh=np.percentile((mult@fp)/(12*n),[2.5,97.5])
            u=v=e=None;bound='无适用上界';why=''
            if level!='force':
                assert min(den)==max(den)
                m=den[0]//2;allow=2*.05*n*min(3,m)
                u,v,e=cap(d.D.values,np.full(len(d),1/len(d)),allow)
                bound='同口径上界低于目标' if u<.80 else '未排除'
            else:why='弱力分层各图权重与杆位数不一，仅描述'
            state='仅点估计达到' if tr>=.8 and fr<=.05 else '本次未达到'
            if n<2:state='未测或样本不足'
            cells.append(dict(cfg=cfg,level=level,part=part,rate=t.rate.iloc[0],noise=t.noise.iloc[0],arm=t.arm.iloc[0],
               ng=n,positions=len(d)//2,n=len(d),pre=int(totals.pre_hit),alarm=int(totals.alarm),top=int(totals.top_hit),unique=int(totals.unique_hit),
               published=int(totals.published),refusal=int(totals.refusal),failed=int(totals.failed),over_budget=int(d.over_budget.sum()),L1=totals.l1/len(d),
               zero_L1=d.zero_l1.mean(),top_rate=tr,top_lo=tl,top_hi=th,fp=int(fp.sum()),health_n=n*12,fp_rate=fr,fp_lo=fl,fp_hi=fh,
               station_min=c.stations.min(),station_max=c.stations.max(),station_sum=c.stations.sum(),channels_sum=c.components.sum(),
               scalars_min=c.scalars.min(),scalars_max=c.scalars.max(),scalars_sum=c.scalars.sum(),reuse_graphs=int(c.alias.sum()),observed=state,
               upper=u,lambda_dual=v,slack_signed=e,guard=margin if u is not None else None,bound_status=bound,reason=why,
               status='探索性描述，按母图配对，非独立确认',source='S2-03/'+('work' if cfg in original else 'work_v1_1_0')+'/scored.csv'))
    for level,part in slices():
        cells.append(dict(cfg='main100_z3',level=level,part=part,rate=100,noise='main',arm='z3',observed='未测或样本不足',
                   bound_status='无适用上界',reason='3p>nZ，不同竖向站不足',source='S2-03/work/unavailable.csv'))
    save('cells.csv',cells)
    return pd.DataFrame(cells)
def coupling():
    dep=R.parent/'dependencies'
    table=[]
    a=csvin(W1/'scored.csv')
    for line,t in a[(a.noise=='main')&(a.projection=='raw')&(a.scenario=='base')].groupby('line'):
        b=t[t.scope=='primary'];h=t[t.scope=='healthy']
        table.append(dict(source='S2-01/work/scored.csv',key='main/raw/base/'+line,group='primary',method='A0_'+line,
                     n=len(b),top=b.top_hit.sum(),unique=b.unique_hit.sum(),L1=b.l1.mean(),zero=b.zero_l1.mean(),fp=h.alarm.sum(),health_n=len(h),
                     budget='4p',limit='固定几何 Z，定阈方式变化，独立健康模拟另列'))
    mix=csvin(dep/'loss.csv')
    m=csvin(W2/'scored.csv')
    for v in mix.itertuples():
        h=m[(m.method==v.method)&(m.scope=='healthy')&(m.scenario=='clean')]
        table.append(dict(source='S2-02/work/scored.csv',key='mix/clean/'+v.group,group=v.group,method=v.method,n=v.n,top=v.top,
                unique=v.correct,L1=v.observed,zero=v.zero,fp=h.alarm.sum(),health_n=len(h),budget='4p',limit='固定混合读数，每个杆位和档位三次重复，新增噪声不是新结构'))
    a=csvin(dep/'reference.csv')
    for v in a[a.scope=='primary'].itertuples():
        h=a[(a.method==v.method)&(a.scenario==v.scenario)&(a.scope=='healthy')].iloc[0]
        table.append(dict(source='S2-06/dependencies/reference.csv',key='Z/'+v.scenario,group='primary',method=v.method,n=v.n,top=v.hit,
             fp=h.alarm,health_n=h.n,budget='2p' if v.method=='nominal' else '4p',limit='逐站参考试验，空间反号压力试验只补报警与定位'))
    t=csvin(W4/'summary.csv')
    for v in t[t.scope.isin(['primary','strong','pair'])].itertuples():
        table.append(dict(source='S2-04/work/summary.csv',key=v.scope+'/'+v.method,group=v.scope,method=v.method,n=v.n,top=v.top3,unique=v.unique,L1=v.L1,
             zero=v.L1_zero,fp=t[(t.method==v.method)&(t.scope=='healthy')].gate.iloc[0],health_n=360,budget='4p',
             H4_mm=v.H4,H4_healthy_mm=v.H4_healthy,mean_fe=v.fe_mean,mean_jac=v.jac_mean,online_median_ms=v.median_ms,online_p95_ms=v.p95_ms,
             limit='共享十杆池、报警及精确试算，H4 为同图合成载，双杆须找全两杆'))
    save('coupling.csv',table)
if __name__=='__main__':
    original=set(csvin(W3/'overview.csv').cfg)
    score,health,cost,full=sheets()
    print('distance',stats['distance_s'],flush=True)
    certs(full)
    c=cells(score,health,cost)
    coupling()
    if not pilot:
        assert len(c)==79*23 and not (c[c.level=='all'].observed=='仅点估计达到').any()
        assert len(c[(c.level=='all')&c.top.notna()])==78
    assert all(sha(p)==h for p,h in inputs.items())
    save('sources.csv',[dict(path=f.relative_to(P).as_posix(),sha256=h) for f,h in inputs.items()])
    stats.update(after=check(),seconds=time.perf_counter()-start,peak_mib=psutil.Process().memory_info().peak_wset/2**20,
        cells=len(c),available=len(c[c.top.notna()]),sample_bounds=len(c[c.upper.notna()]),hashes_unchanged=True,outputs={f.name:sha(f) for f in outputs})
    if not pilot:(R/'run.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
    print('finished',stats['seconds'],stats['peak_mib'])
