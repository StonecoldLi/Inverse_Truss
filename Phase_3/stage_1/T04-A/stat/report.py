"""T04-A. Read-only aggregation of already scored, frozen development cases."""
import os, sys, csv, json, datetime, hashlib, time, traceback, platform, itertools
from pathlib import Path
from functools import lru_cache
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[k]='1'
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_info
D=Path(__file__).resolve().parent
ROOT=D.parent
N_BOOT=2000
SEED=11
PERCENT=[1,5,10,25,50,100]
LAYOUTS=['geo','rand']
BUDGET=['budget12','budget6x2','repeat_shared','repeat_ind']
CURVE=[f'{kind}{k:02d}' for kind in LAYOUTS for k in PERCENT]
EFFORT=['points','current','health','sensors','loads','frames','health_loads','health_frames','strain_gauges','dynamic_sessions','dim']
SCOPE=['primary','strong','pair','d10','d25','d50','d80']
KEYS=['condition','method']
SKEY=KEYS+['scope']
GRKEY=SKEY+['g']
INFO=['g','fold','scale','family','design','floor','free_z']
inputs=[ROOT/'cases.csv',ROOT/'split.csv',ROOT/'score.json',ROOT/'freeze.json']
stamp=datetime.datetime.now().astimezone().strftime('%Y%m%dT%H%M%S_%f')
files={}
events=[]

def guard(name,args):
    if name!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    write=bool(args[2] & (os.O_TRUNC|os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_APPEND))
    if ROOT.parents[2] not in p.parents and not write:return
    permitted=D in p.parents or (not write and p in inputs)
    events.append([now(),str(p.relative_to(ROOT)) if ROOT in p.parents else str(p),int(write),int(permitted)])
    if not permitted:raise PermissionError(str(p))

def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
        return h.hexdigest()

def emit(name,v):
    p=D/name
    if isinstance(v,pd.DataFrame):
        b=v.to_csv(index=False,float_format='%.13g',line_terminator='\n').encode('utf-8-sig')
    else:b=v.encode('utf8')
    if p.exists():
        assert p.read_bytes()==b,('changed output',p.name)
    else:
        with p.open('xb') as f:f.write(b)
    files[p.name]=sha(p)

def read(p):
    return pd.read_csv(p,encoding='utf-8-sig',dtype={k:str for k in ['g','member','member2','first','top','role']},
                       low_memory=False,float_precision='round_trip')
def validate(c,orig):
    assert not c.duplicated(KEYS+['g','row']).any(),'duplicate case'
    assert set(c.scope)<={'healthy','primary','strong','pair'}
    meta=c[['g','fold','scale','family','design','floor']].drop_duplicates().sort_values('g')
    meta=meta.reset_index(drop=True)
    assert len(meta)==30 and meta.g.is_unique and set(meta.g)==set(str(i) for i in range(25,55))
    src=orig.set_index('g').loc[meta.g]
    for k in ['fold','scale','family','design']:
        assert np.array_equal(meta[k],src[k]),k
    assert (src.groupby('fold').size()==10).all() and (src.groupby(['scale','family']).size()==2).all()
    assert np.array_equal(meta.floor.to_numpy(),(src[['sigma_C06','sigma_WX']]==.01).sum(axis=1).to_numpy())
    meta['free_z']=src.free_z.to_numpy()
    meta['size']=np.where(meta.scale.isin(['S1','S2','S3']),'S1-S3','S4-S5')
    assert set(meta[meta.floor==2].g)=={'25','26','28'}
    assert set(meta[meta.design==1].g)=={'35','45'}
    ref=c[(c.condition=='geo10')&(c.method=='A0')]
    labels=['scope','member','member2','d','d2','role']
    a=ref.set_index(['g','row'])[labels].fillna('')
    assert len(a)==1200 and not a.index.has_duplicates
    joined=a.reindex(pd.MultiIndex.from_frame(c[['g','row']]))
    for k in labels:assert (joined[k].to_numpy()==c[k].fillna('').to_numpy()).all(),('misaligned',k)
    count=c.groupby(GRKEY).size().unstack('scope')
    assert (count[['healthy','primary','strong']]==12).all().all()
    assert (count.pair.fillna(4)==4).all()
    for _,z in count.groupby(level=[0,1]):
        assert len(z)==30 and z.pair.notna().sum() in [0,30], 'missing cells'
    d=ref[ref.scope.isin(['primary','strong'])]
    cells=d.groupby(['g','role','d']).size()
    assert len(cells)==30*3*4 and (cells==2).all()
    for scope,rates in [('primary',{.1,.25}),('strong',{.5,.8})]:
        x=d[d.scope==scope]
        assert set(x.d)==rates and x.groupby(['g','member']).size().eq(2).all()
    for col in ['tol_ok','above','alarm','raw_top','top_hit','hit','refusal','failed','valid']:
        assert c[col].isin([0,1]).all(),col
    assert (c.hit<=c.top_hit).all() and (c.valid<=c.hit).all()
    unknown=c[c.condition=='unknown']
    if len(unknown):
        assert unknown.valid.eq(0).all() and unknown[['error','l1','rate','prob','lo','hi']].isna().all().all()
    ok=(c.alarm==1)&(c.refusal==0)&(c.failed==0)
    assert ((c.raw_top==1)&ok).eq(c.top_hit==1).all()
    assert ((c.alarm==1)==((c.tol_ok==1)&(c.above==1)&(c.failed==0))).all()
    assert (c[c.scope=='healthy'].top_hit==0).all()
    p=ref[ref.scope=='primary']
    fp=ref[ref.scope=='healthy'].alarm.sum()
    assert [fp,p.alarm.sum(),p.raw_top.sum(),p.top_hit.sum(),p.hit.sum()]==[17,26,14,6,4]
    assert ref.failed.sum()==0
    for alg,goal in [('Simple',7),('P10',9)]:
        base=c[(c.condition=='geo10')&(c.method==alg)&(c.scope=='primary')]
        assert len(base)==360 and base.top_hit.sum()==goal
    assert c[c.condition.isin(BUDGET)].current.eq(12).all()
    assert set(CURVE+BUDGET)<=set(c.condition)
    for prefix in LAYOUTS:
        for v in PERCENT:
            rows=c[c.condition==f'{prefix}{v:02d}']
            assert np.array_equal(rows.points,(rows.g.map(src.free_z)*v+99)//100)
    avail=count.groupby(level=KEYS).count().reset_index()
    emit('availability.csv',avail)
    return meta

def normalize(c):
    for k in ['prob','lo','hi','l1','error','in_screen','candidates','ms','prob_ms']+EFFORT:
        if k not in c:c[k]=np.nan
    assert c.prob.dropna().between(0,1).all()
    has_interval=c.lo.notna()&c.hi.notna()&c.scope.isin(['primary','strong'])
    assert ((c.lo<=c.hi)&(c.lo>=-1e-10)&(c.hi<=.8+1e-9))[has_interval].all()
    c['interval']=((c.valid==1)&has_interval).astype(int)
    c['inside']=((c.interval==1)&(c.d>=c.lo)&(c.d<=c.hi)).astype(int)
    c['width']=(c.hi-c.lo).where(c.interval==1)
    c['true_damage']=(c.scope!='healthy').astype(int)
    c['sqerr']=(c.prob-c.true_damage)**2
    c['over_without_gain']=((c.above==1)&(c.tol_ok==0)).astype(int)
    single_choice=(c.issued==1) if 'issued' in c else c['first'].notna()
    c['wrong']=((c.alarm==1)&(c.refusal==0)&single_choice&(c.hit==0)).astype(int)
    c['allowed_after_gate']=c.tol_ok
    c['estimate_err']=c.error.where(c.valid==1)
    c['missed_candidate']=c.in_screen.eq(0).astype(int)
    c['false_alarm']=c.alarm.where(c.scope=='healthy',0)
    c['list_size']=c.extra+c.recovered
    c['detected_top']=c.top_hit
    return c

def add_rates(c):
    single=c[c.scope.isin(['primary','strong'])].copy()
    single['scope']=single.d.map({.1:'d10',.25:'d25',.5:'d50',.8:'d80'})
    return pd.concat([c[c.scope!='healthy'],single],ignore_index=True)

D_COUNT=['above','tol_ok','over_without_gain','alarm','raw_top','top_hit','hit','wrong','refusal','failed','valid',
         'recovered','extra','list_size','interval','inside','missed_candidate']
H_COUNT=['above','tol_ok','over_without_gain','alarm','refusal','failed','wrong']
def graph_frame(d,h,meta):
    gb=d.groupby(GRKEY)
    t=gb[D_COUNT].sum()
    t['n']=gb.size()
    t['errsum']=gb.estimate_err.sum()
    t['err_n']=gb.estimate_err.count()
    t['l1_sum']=gb.l1.sum()
    t['l1_n']=gb.l1.count()
    t['interval_width_sum']=gb.width.sum()
    t['score_sq_sum']=gb.sqerr.sum()
    t['prob_n']=gb.prob.count()
    t['screen_hits']=gb.in_screen.sum()
    t['screen_n']=gb.in_screen.count()
    t['candidates_mean']=gb.candidates.mean()
    for k in EFFORT:
        t[k+'_mean']=gb[k].mean()
        t[k+'_min']=gb[k].min()
        t[k+'_max']=gb[k].max()
    ht=h.groupby(KEYS+['g'])
    l=ht[H_COUNT].sum().add_prefix('h_')
    l['health_n']=ht.size()
    l['h_score_sq_sum']=ht.sqerr.sum()
    l['h_prob_n']=ht.sqerr.count()
    l['h_current_mean']=ht.current.mean()
    l['h_health_mean']=ht.health.mean()
    z=t.reset_index().merge(l.reset_index(),on=KEYS+['g'],validate='many_to_one')
    z=z.merge(meta,on='g',validate='many_to_one').rename(columns={'h_alarm':'false_alarm'})
    z['point_fraction']=z.points_mean/z.free_z
    z['false_rate']=z.false_alarm/z.health_n
    for k in ['raw_top','alarm','top_hit','hit','valid']:z[k+'_rate']=z[k]/z.n
    z['l1_mean']=(z.l1_sum/z.n).where(z.l1_n==z.n)
    z['top_after_alarm']=z.top_hit/z.alarm.replace(0,np.nan)
    z['mae_hit']=z.errsum/z.err_n.replace(0,np.nan)
    assert z.groupby(SKEY).size().eq(30).all() and z.groupby(SKEY).n.nunique().eq(1).all()
    emit('graphs.csv',z)
    return z

@lru_cache(None)
def mass(n):
    ix=np.random.default_rng(SEED).integers(0,n,size=(N_BOOT,n))
    return (np.eye(n)[ix].sum(axis=1)/n).copy()
def ci(a):
    # a is graph x row. Each row is compared on the same mother-graph draws.
    if len(a)<3:return np.full((2,a.shape[1]),np.nan)
    return np.quantile(mass(len(a))@a,[.025,.975],axis=0)
def grouping(meta):
    yield 'all','all',meta.g.tolist()
    for field in ['family','scale','size','design','floor']:
        for k,v in meta.groupby(field):
            yield field,str(k),v.g.tolist()

def interval_frame(t,z):
    columns=['raw_top_rate','alarm_rate','top_hit_rate','hit_rate','valid_rate','false_rate']
    a=z.set_index(GRKEY)[columns].sort_index()
    n=z.g.nunique()
    assert a.index.droplevel('g').unique().equals(t.index)
    for k in columns:
        m=a[k].to_numpy().reshape(-1,n).T
        assert np.allclose(m.mean(axis=0),t[k].to_numpy(),atol=1e-12,rtol=0)
        t[k+'_lo'],t[k+'_hi']=ci(m)
    return t

def table(z,axis,name):
    block=z.groupby(SKEY)
    agg=D_COUNT+['n','errsum','err_n','l1_sum','l1_n','interval_width_sum','score_sq_sum','prob_n',
                 'screen_hits','screen_n','health_n','h_score_sq_sum','h_prob_n','false_alarm']+['h_'+k for k in H_COUNT if k!='alarm']
    out=block[agg].sum()
    out['n_graph']=block.size()
    out['bootstrap_draws']=N_BOOT if z.g.nunique()>=3 else 0
    for k in ['above','tol_ok','alarm','raw_top','top_hit','hit','valid','refusal','failed']:
        out[k+'_rate']=out[k]/out.n
    out['false_rate']=out.false_alarm/out.health_n
    out['top_after_alarm']=out.top_hit/out.alarm.replace(0,np.nan)
    out['candidate_recall']=out.screen_hits/out.screen_n.replace(0,np.nan)
    out['mae_hit']=out.errsum/out.err_n.replace(0,np.nan)
    out['l1_sum']=out.l1_sum.where(out.l1_n==out.n)
    out['l1_mean']=out.l1_sum/out.n
    for k in EFFORT:
        out[k+'_min']=block[k+'_min'].min()
        out[k+'_mean']=block[k+'_mean'].mean()
        out[k+'_max']=block[k+'_max'].max()
    for k in ['point_fraction','h_current_mean','h_health_mean','candidates_mean']:
        out[k]=block[k].mean()
    ispair=out.index.get_level_values('scope')=='pair'
    out['rod_recall']=out.recovered/(out.n*np.where(ispair,2,1))
    out['extra_per_case']=out.extra/out.n
    out['mean_list_size']=out.list_size/out.n
    out['conditional_95']=out.inside/out.interval.replace(0,np.nan)
    out['width95']=out.interval_width_sum/out.interval.replace(0,np.nan)
    supported=(out.prob_n==out.n)&(out.h_prob_n==out.health_n)&(~ispair)
    out['brier_n']=(out.n+out.health_n).where(supported)
    out['brier']=(out.score_sq_sum+out.h_score_sq_sum)/out.brier_n
    out['e2e_95']=(out.inside/out.n).where(supported)
    out=interval_frame(out,z)
    out['fp_over']=out.false_rate>.05
    out['point_met']=(out.false_rate<=.05)&(out.top_hit_rate>=.8)
    out['interval_met']=((out.false_rate_hi<=.05)&(out.top_hit_rate_lo>=.8)).astype(float).where(out.bootstrap_draws>0)
    out['axis']=axis;out['level']=name
    out=out.reset_index()
    priority=SKEY+['axis','level','n_graph','n','health_n','false_alarm','false_rate','false_rate_lo','false_rate_hi',
                  'alarm','raw_top','top_hit','top_after_alarm','top_hit_rate','top_hit_rate_lo','top_hit_rate_hi',
                  'hit','valid','refusal','failed','point_met','interval_met']
    return out[priority+[k for k in out if k not in priority]]

def with_timing(all_rows,d,h):
    dg=d.groupby(SKEY);hg=h.groupby(KEYS)
    s=pd.DataFrame({'median_ms':dg.ms.median(),'p95_ms':dg.ms.quantile(.95),'timed_n':dg.ms.count(),
                    'prob_median_ms':dg.prob_ms.median(),'prob_p95_ms':dg.prob_ms.quantile(.95),
                    'prob_timed_n':dg.prob_ms.count()})
    hs=pd.DataFrame({'health_ms':hg.ms.median(),'health_p95_ms':hg.ms.quantile(.95),'health_timed_n':hg.ms.count(),
                    'health_prob_median_ms':hg.prob_ms.median(),'health_prob_p95_ms':hg.prob_ms.quantile(.95),
                    'health_prob_timed_n':hg.prob_ms.count()})
    return all_rows.merge(s.reset_index(),on=SKEY,validate='one_to_one').merge(hs.reset_index(),on=KEYS,validate='many_to_one')

def pair_index(columns):
    choices=set(columns); pairs={}
    def add(a,b,typ):
        if a in choices and b in choices and a!=b:
            pairs.setdefault((a,b),[]).append(typ)
    for c,m in columns:
        add((c,m),('geo10',m),'reference')
        if m!='A0':add((c,m),(c,'A0'),'algorithm')
    for m in sorted(set(k[1] for k in columns)):
        for prefix in LAYOUTS:
            tags=[f'{prefix}{n:02d}' for n in PERCENT]
            for small,big in zip(tags,tags[1:]):
                add((big,m),(small,m),'adjacent')
        for n in PERCENT:add((f'geo{n:02d}',m),(f'rand{n:02d}',m),'layout')
        for a,b in itertools.combinations(BUDGET,2):add((b,m),(a,m),'budget')
        for a,b in [('fix05','fix01'),('fix20','fix05'),('prop05','prop01'),('prop20','prop05')]:
            add((a,m),(b,m),'noise')
    return pairs

def paired(d,h,meta):
    ans=[]
    hm=h.pivot(index=['g','row'],columns=KEYS,values='alarm').sort_index()
    for scope,w in d.groupby('scope'):
        valkeys=['top_hit','alarm','raw_top','hit','failed','valid','l1']
        mat=w.pivot(index=['g','row'],columns=KEYS,values=valkeys).sort_index()
        cols=mat['top_hit'].columns.tolist()
        names=pair_index(cols)
        if not names:continue
        nn=len(mat)//30
        left,right=map(list,zip(*list(names)))
        def vals(q,which,b):
            a=q[which].to_numpy(dtype=float)
            assert np.array_equal(q.index.get_level_values('g'),np.repeat(meta.g.to_numpy(),b))
            return a.reshape(30,b,-1)
        target=vals(mat.top_hit,left,nn)
        ref=vals(mat.top_hit,right,nn)
        left_fp=vals(hm,left,12)
        right_fp=vals(hm,right,12)
        assert np.isfinite(target+ref).all() and np.isfinite(left_fp+right_fp).all()
        units={}
        for k in valkeys:
            units[k]=(vals(mat[k],left,nn)-vals(mat[k],right,nn)).mean(axis=1)
        units['fp']=(left_fp-right_fp).mean(axis=1)
        for axis,name,graphs in grouping(meta):
            if axis!='all' and scope not in ['primary','strong','pair']:continue
            choose=meta.g.isin(graphs).to_numpy()
            t=target[choose];r=ref[choose]
            nh=len(graphs)
            out=pd.DataFrame([(a[0],a[1],b[0],b[1],'|'.join(group)) for (a,b),group in names.items()],
                             columns=['left','method','right','reference_method','contrast'])
            out['scope']=scope;out['axis']=axis;out['level']=name;out['n_graph']=nh
            out['n']=nh*nn;out['health_n']=nh*12
            out['left_top']=t.sum(axis=(0,1)).astype(int)
            out['right_top']=r.sum(axis=(0,1)).astype(int)
            out['gain']=(t>r).sum(axis=(0,1));out['loss']=(t<r).sum(axis=(0,1))
            out['shared']=(t*r).sum(axis=(0,1)).astype(int)
            out['new_fp']=(left_fp[choose]>right_fp[choose]).sum(axis=(0,1))
            out['removed_fp']=(left_fp[choose]<right_fp[choose]).sum(axis=(0,1))
            out['graphs_up']=((t-r).sum(axis=1)>0).sum(axis=0)
            out['graphs_down']=((t-r).sum(axis=1)<0).sum(axis=0)
            for k in ['top_hit','fp','alarm','raw_top','hit','valid','failed','l1']:
                a=units[k][choose]*(1 if k=='l1' else 100)
                key=k+('_delta' if k=='l1' else '_pp')
                out[key]=a.mean(axis=0)
                if (axis=='all' and k in ['top_hit','fp','alarm','raw_top','hit','l1']) or k in ['top_hit','fp']:
                    out[key+'_lo'],out[key+'_hi']=ci(a)
            out['bootstrap_draws']=N_BOOT if nh>=3 else 0
            assert np.allclose((out.gain-out.loss)*100/out.n,out.top_hit_pp,atol=1e-11)
            assert np.allclose((out.new_fp-out.removed_fp)*100/out.health_n,out.fp_pp,atol=1e-11)
            ans.append(out)
    z=pd.concat(ans,ignore_index=True)
    main=z[z.axis=='all'].copy()
    emit('paired.csv',main)
    emit('paired_strata.csv',z[z.axis!='all'])
    emit('adjacent.csv',main[main.contrast.str.contains('adjacent')])
    emit('budget_pairs.csv',main[main.contrast.str.contains('budget')])
    return main

def calibrate(x):
    # The disclosed prior is for health versus one damaged member, never dual damage.
    a=x[x.scope.isin(['healthy','primary','strong'])]
    bins=[]
    for (cond,method),v in a.groupby(KEYS):
        if not v.prob.notna().any():continue
        for scope in ['primary','strong']:
            p=v[v.scope.isin([scope,'healthy'])]
            if not p.prob.notna().all():continue
            assert len(p)==720
            label=np.minimum(np.floor(p.prob*10).astype(int),9)
            for j in range(10):
                r=p[label==j]
                bins.append(dict(condition=cond,method=method,scope=scope,bin=j,lower=j/10,upper=(j+1)/10,
                    n=len(r),graphs=r.g.nunique(),mean_p=r.prob.mean(),fraction=r.true_damage.mean(),
                    positives=r.true_damage.sum(),brier_sum=r.sqerr.sum()))
    t=pd.DataFrame(bins)
    if len(t):
        assert t.groupby(SKEY).n.sum().eq(720).all()
        emit('probability_bins.csv',t)
    return t

def curves(t,z):
    q=t[t.condition.isin(CURVE)].copy()
    q['nominal_percent']=q.condition.str.extract(r'(\d+)$',expand=False).astype(int)
    q['layout']=q.condition.str.replace(r'\d+','',regex=True)
    q=q.sort_values(['method','scope','layout','nominal_percent'])
    assert q.points_min.ge(1).all()
    emit('curves.csv',q)
    rows=[]
    for (m,k,sc),v in q.groupby(['method','layout','scope']):
        scores=v.nominal_percent
        meets=v.point_met
        supports=(v.interval_met==1)
        rows.append(dict(method=m,layout=k,scope=sc,tested='|'.join(map(str,scores.tolist())),
            point_count=int(meets.sum()),min_point=scores[meets].min(),supported_count=int(supports.sum()),
            min_supported=scores[supports].min(),fp_exceed=int(v.fp_over.sum()),max_top=v.top_hit_rate.max()))
    emit('feasibility.csv',pd.DataFrame(rows))
    emit('budget.csv',t[t.condition.isin(BUDGET)])
    x=z[(z.condition.isin(CURVE+BUDGET))&(z.scope=='primary')].copy()
    assert (x.points_min==x.points_max).all()
    a=x[['g','family','scale','design','floor','free_z','condition','point_fraction']+[k+'_mean' for k in EFFORT]].drop_duplicates()
    assert not a.duplicated(['condition','g']).any()
    a['nominal_percent']=a.condition.str.extract(r'(?:geo|rand)(\d+)$',expand=False)
    emit('actual_counts.csv',a.sort_values(['g','condition']))
    cost=t[(t.scope=='primary')&t.condition.isin(BUDGET)]
    emit('budget_costs.csv',cost[['condition','method','n','health_n']+[k+'_mean' for k in EFFORT]+
       ['false_alarm','top_hit','hit','median_ms','p95_ms','prob_median_ms','prob_p95_ms']])

def aggregate():
    c=read(inputs[0]);sp=read(inputs[1])
    binding=json.loads(inputs[2].read_text(encoding='utf-8-sig'))
    assert binding['sha']==sha(inputs[0]) and binding['submission']==sha(inputs[3])
    assert binding['n']==len(c) and binding['failed']==int(c.failed.sum())
    assert binding['cuts']==3*len(c[KEYS].drop_duplicates())
    meta=validate(c,sp)
    c=normalize(c)
    emit('failures.csv',c[c.failed==1])
    d=add_rates(c);h=c[c.scope=='healthy'].copy()
    z=graph_frame(d,h,meta)
    blocks=[]
    for axis,name,graphs in grouping(meta):
        q=z[z.g.isin(graphs)]
        if axis!='all':q=q[q.scope.isin(['primary','strong','pair'])]
        result=table(q,axis,name)
        if axis=='all':all_rows=with_timing(result,d,h)
        else:blocks.append(result)
    emit('results.csv',all_rows)
    emit('strata.csv',pd.concat(blocks,ignore_index=True))
    paired_result=paired(d,h,meta)
    bins=calibrate(c)
    if len(bins):
        v=bins.groupby(SKEY).brier_sum.sum()/720
        assert np.allclose(v,all_rows.set_index(SKEY).loc[v.index].brier)
    curves(all_rows,z)
    draw(all_rows,bins)
    return dict(input_rows=len(c),n_failed=int(c.failed.sum()),cond=len(c.condition.unique()),
                combinations=len(c[KEYS].drop_duplicates()),graphs=len(meta),aggregate_rows=len(all_rows),
                comparisons=len(paired_result),stratified_rows=sum(len(b) for b in blocks),
                draws=N_BOOT,seed=SEED,calibration_bins=len(bins))

def main():
    if not __debug__:raise RuntimeError('Assertions required')
    start=time.perf_counter()
    sys.addaudithook(guard)
    receipt=dict(command=[sys.executable,'-I','-B',str(Path(__file__).resolve())],
        started=now(),python=sys.version,platform=platform.system(),cpu=os.environ.get('PROCESSOR_IDENTIFIER'),
        packages={'numpy':np.__version__,'pandas':pd.__version__,'psutil':psutil.__version__},ok=False)
    try:
        receipt['before']=threadpool_info()
        assert all(r['num_threads']==1 for r in receipt['before'])
        pins=inputs+[D/'report.py',D/'charts.py']
        receipt['inputs']={str(p.relative_to(ROOT)):sha(p) for p in pins}
        exec(compile((D/'charts.py').read_text(encoding='utf-8'),'charts.py','exec'),globals())
        receipt['summary']=aggregate()
        receipt['after']=threadpool_info()
        assert all(r['num_threads']==1 for r in receipt['after'])
        assert receipt['inputs']=={str(p.relative_to(ROOT)):sha(p) for p in pins}
        receipt['ok']=True
        print(json.dumps(receipt['summary']))
    except BaseException:
        receipt['error']=traceback.format_exc()
        raise
    finally:
        receipt['outputs']=files
        receipt['ended']=now()
        receipt['seconds']=time.perf_counter()-start
        mem=psutil.Process().memory_info()
        receipt['peak_bytes']=getattr(mem,'peak_wset',mem.rss)
        path=D/f'access_{stamp}.csv'
        before=events.copy()
        with path.open('x',newline='',encoding='utf-8-sig') as f:
            a=csv.writer(f);a.writerow(['time','relative_to_T04A','write','allowed']);a.writerows(before)
        receipt.update(access=path.name,events=len(before),blocked=sum(1-r[-1] for r in before),events_sha=sha(path))
        p=D/f'receipt_{stamp}.json'
        with p.open('x',encoding='utf8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
        print(p.name,receipt['ok'],receipt['seconds'])

if __name__=='__main__':main()
