"""Only score frozen anonymous estimates. No third-load inputs, no model selection."""
from common import *
import math
import numpy as np
import pandas as pd
from initial import complete
# The bounded FP64 coefficient inversion can round to the next machine number.
# Do not alter any submitted rate or relax the physical domain for new fits.
MAX_STORED=np.nextafter(np.float64(.8),np.inf)
def valid_estimate(hit,rate):
    return hit & np.isfinite(rate) & (rate>=0.) & (rate<=MAX_STORED)
NETS=['B','BX','Bplus','Mask','Shuffle']
def frame(p):return pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip',dtype={'g':str,'member':str,'member2':str})
def write(a,p):a.to_csv(path(p+'.csv'),encoding='utf-8-sig',index=False)
def pin():
    net=obj('nn/inference.json')
    assert net['inputs']==hashfile('pins.json') and net['model']==hashfile('nn/model.pt')
    pins={**net['files'],**obj('a0/index.json'),**obj('c10/index.json')}
    for k,h in pins.items():need(hashfile(k)==h,k)
    for g in ids(25):
        f='adv/'+g+'.npz';pins[f]=hashfile(f)
    for g in ('00','25'):
        f='adv/pair_'+g+'.npz';pins[f]=hashfile(f)
    need(len(pins)==192,'predicted batches')
    if not (D/'evaluation/submission.json').exists():dump('evaluation/submission.json',dict(time=now(),inputs=hashfile('pins.json'),files=pins))
    else:need(obj('evaluation/submission.json')['files']==pins,'changed candidates')
    return pins
def extract():
    rows=[]
    for g in ids():
        reg=load('registry/'+g+'.npz');files={m:load(k+'/'+g+'.npz') for m,k in [('A0','a0'),('C10','c10'),('B','nn')]}
        if int(g)<25:files['A1']=load('adv/'+g+'.npz')
        net=files['B'];ids1=reg['member_ids']
        n=len(net['B_score'])
        for m in ['A0','C10',*NETS]+(['A1'] if 'A1' in files else []):
            for j in range(n):
                p=lo=hi=np.nan;screen='';candidates=len(ids1);tol_ok=True
                if m in NETS:
                    p=s=float(net[m+'_score'][j])
                    t=time.perf_counter()
                    values=net[m+'_logits'][j].astype(float)
                    ix,ends=complete(-values,3,1e-7+1.e-10*abs(values).max())
                    group=ends[0]
                    idx=ix[:max([0]+[z for z in ends if z<=3])]
                    h=net[m+'_d'][j,idx]
                    if len(idx):
                        lo=float(net[m+'_lo'][j,idx[0]]);hi=float(net[m+'_hi'][j,idx[0]])
                    cost=net[m+'_ms'][j]+ms(t)
                else:
                    a=files[m];s=a['score'][j];group=a['group'][j];cost=a['ms'][j]
                    idx=a['top'][j];idx=idx[idx>=0];h=a['d'][j,:len(idx)]
                    if m!='A1':tol_ok=a['gap'][j]>1e-7+1e-10*a['d0'][j]
                    if m=='C10':
                        pool=a['screen'][j];pool=pool[pool>=0]
                        screen='|'.join(ids1[pool]);candidates=len(pool)
                        cost+=net['B_ms'][j]
                        need(set(idx)<=set(pool),'C10')
                need(np.isfinite(s) and np.all(valid_estimate(True,h)) and len(set(idx))==len(idx)<=3,(m,g,j))
                rows.append(dict(g=g,row=j,method=m,score=s,group_n=group,tol_ok=int(tol_ok),candidates=candidates,screen=screen,prob=p,
                    top='|'.join(ids1[idx]),first=ids1[idx[0]] if group==1 else '',rate=h[0] if group==1 else np.nan,
                    amplitudes='|'.join(map(str,h)),lo=lo,hi=hi,ms=cost))
    return pd.DataFrame(rows)
def score():
    pins=pin()
    pred=extract()
    if (D/'evaluation/anonymous.csv').exists():
        # Re-decode every frozen estimate and match the previous record before retaining its elapsed time.
        if (D/'revision/prior.json').exists():
            need(hashfile('evaluation/anonymous.csv')==obj('revision/prior.json')['files']['evaluation/anonymous.csv'],'frozen anonymous')
        previous=pd.read_csv('evaluation/anonymous.csv',encoding='utf-8-sig',dtype={k:str for k in
            ('g','first','top','screen','amplitudes')},float_precision='round_trip')
        for k in ('first','top','screen','amplitudes'):previous[k]=previous[k].fillna('')
        pd.testing.assert_frame_equal(pred.drop(columns='ms'),previous.drop(columns='ms'),check_exact=True,check_dtype=False)
        pred['ms']=previous['ms'].to_numpy()
    else:write(pred,'evaluation/anonymous')
    cases=frame('private/cases.csv')
    split=frame('split.csv')
    a=cases.merge(split[['g','family','scale','design']],on='g',validate='many_to_one').merge(pred,on=['g','row'],validate='one_to_many')
    need(len(a)==6211*7+3775,'rows')
    a['db']=np.where(a.pool=='dev','dev','train')
    a['cal_fold']=(a.fold+1)%3
    a['target']=a.i>=0
    a['second']=a.j>=0
    a['scope']=np.select([a.kind.isin(['clean','blind']),a.kind=='bias',a.kind=='pair',a.kind=='healthy',a.d.isin([.1,.25]),a.d.isin([.5,.8])],
                      [a.kind,'bias_'+a.effect,'pair','healthy','primary','strong'],default='continuous')
    health=a[(a.kind=='healthy')&(a.pool!='fit')]
    threshold=[];members=[]
    for (db,ns,m,f),t in health.groupby(['db','noise','method','fold']):
        n=len(t);rank=math.ceil(.95*(n+1));need(n>=28 and rank<=n,(db,f,n))
        v=np.sort(t.score.to_numpy())[rank-1]
        threshold.append(dict(db=db,noise=ns,method=m,cal_fold=f,eval_fold=(f-1)%3,cal_n=n,rank=rank,cut=v,
          calibration_graphs='|'.join(sorted(t.g.unique())),strict_calibration_exceed=int((t.score>v).sum())))
        members.extend([dict(db=db,noise=ns,method=m,cal_fold=f,eval_fold=(f-1)%3,g=q.g,row=q.row,baseline_id=q.baseline_id,score=q.score)
                        for q in t.itertuples()])
    table('evaluation/thresholds.csv',threshold);table('evaluation/calibration_keys.csv',members)
    a=a.merge(pd.DataFrame(threshold)[['db','noise','method','cal_fold','cut']],on=['db','noise','method','cal_fold'],how='left',validate='many_to_one')
    check=a.noise!='clean'
    need(a.loc[check,'cut'].notna().all(),'threshold')
    a.loc[~check,'cut']=0.
    a['alarm']=(a.score>a.cut)&(a.tol_ok==1)
    a['refusal']=(a.group_n==0)|(a.alarm&(a.group_n>3))
    a['issued']=a.alarm&(a.group_n==1)
    a['hit']=a.issued&a.target&~a.second&(a.member==a['first'])
    a['wrong']=a.issued&a.target&~a.hit
    a['failed']=0
    counts=[];short=[]
    for row in a.itertuples():
        q=set(row.top.split('|'))-{''} if row.alarm and not row.refusal else set()
        actual={v for v in (row.member,row.member2) if pd.notna(v)}
        counts.append([len(q),len(actual&q),bool(actual and actual<=q),len(q-actual)])
        short.append(bool(actual and actual<=set(row.screen.split('|'))) if row.method=='C10' else np.nan)
    a[['top_n','recovered','top_hit','extra']]=np.array(counts,dtype=int)
    a['in_screen']=short
    a['issued_d']=np.where(a.issued,a.rate,0.)
    a['error']=np.where(a.hit,abs(a.d-a.rate),np.nan)
    a['l1']=a.d+a.d2+a.issued_d-2*np.where(a.issued&(a['first']==a.member),np.minimum(a.d,a.issued_d),
                             np.where(a.issued&(a['first']==a.member2),np.minimum(a.d2,a.issued_d),0.))
    a['valid']=valid_estimate(a.hit,a.rate)
    a['err05']=a.error<=.05
    a['brier']=(a.prob-a.target.astype(float))**2
    a['covered']=np.where(a.prob.notna(),a.hit&(a.lo<=a.d)&(a.d<=a.hi),np.nan)
    a['width']=np.where(a.hit,a.hi-a.lo,np.nan)
    a['predicted_top']=a.top.where(a.alarm&~a.refusal,'')
    a['predicted_member']=a['first'].where(a.issued,'')
    a['stratum']=np.where(a.scale.isin(['S1','S2','S3']),'S1-S3','S4-S5')
    need(a[a.kind=='single'].groupby(['g','row']).baseline_id.nunique().max()==1,'paired')
    write(a,'evaluation/cases')
    write(a[(a.target)&(a.top_hit==0)][['g','row','method','member','d','member2','d2','pool','noise','scope','alarm','refusal','predicted_top','in_screen']],'evaluation/misses')
    write(a.loc[a.failed==1,['g','row','method','failed']],'failures')
    result_tables(a[a.noise!='clean'].copy())
    pairs(cases)
    return dict(rows=len(a),predictions=len(pins),calibrations=len(threshold),failures=int(a.failed.sum()),uncovered=int(((a.top_hit==0)&a.target).sum()))
def rates(a,by):
    gb=a.groupby(by,dropna=False)
    q=gb[['alarm','hit','top_hit','wrong','valid','err05','refusal','failed','recovered','extra']].sum().assign(n=gb.size())
    q['mae_hit']=gb.error.mean();q['l1_mean']=gb.l1.mean();q['l1_sum']=gb.l1.sum()
    q['e2e_95']=gb.covered.mean();q['width95_hit']=gb.width.mean();q['damage_brier']=gb.brier.mean()
    q['median_ms']=gb.ms.median();q['p95_ms']=gb.ms.quantile(.95)
    q['screen_hits']=gb.in_screen.apply(lambda v:v.sum() if v.notna().any() else np.nan)
    for k in ('alarm','hit','top_hit','valid'):q[k+'_rate']=q[k]/q.n
    q['top_after_alarm']=q.top_hit/q.alarm.replace(0,np.nan)
    return q.reset_index()
def result_tables(a):
    base=['pool','noise','method']
    damaged=a[a.target].copy();healthy=a[~a.target].copy()
    healthy['scope']=np.where(healthy.kind=='bias',healthy.scope,'nominal')
    damaged['reference']=np.where(damaged.kind=='bias',damaged.scope,'nominal')
    for name,cols in [('results',[]),('evaluation/scale',['stratum']),('evaluation/graphs',['g','family','scale','design']),('evaluation/strata',['family','scale']),('evaluation/by_rate',['d','role'])]:
        hcols=[] if name.endswith('by_rate') else cols
        x=rates(damaged,base+['scope','reference']+cols)
        h=healthy.groupby(base+['scope']+hcols).agg(health_n=('row','size'),false_alarm=('alarm','sum'),health_brier=('brier','mean')).reset_index().rename(columns={'scope':'reference'})
        v=x.merge(h,on=base+['reference']+hcols,validate='many_to_one')
        need(len(v)==len(x),name)
        v['false_rate']=v.false_alarm/v.health_n
        v['brier']=(v.health_brier*v.health_n+v.damage_brier*v.n)/(v.n+v.health_n)
        v['pair_recall']=np.where(v.scope=='pair',v.recovered/(2*v.n),np.nan)
        write(v,name)
    write(healthy.groupby(base+['scope','g']).agg(n=('row','size'),alarm=('alarm','sum'),refusal=('refusal','sum')).reset_index(),'evaluation/health')
    v=a[(a.pool=='dev')&(a.scope.isin(['primary','healthy']))&a.prob.notna()].copy()
    v['bin']=(10*v.prob).astype(int).clip(0,9)
    write(v.groupby(['method','noise','bin']).agg(n=('row','size'),mean_probability=('prob','mean'),observed=('target','mean'),brier=('brier','mean')).reset_index(),'evaluation/reliability')
    dev=damaged[(damaged.pool=='dev')&damaged.scope.isin(['primary','strong'])]
    p=dev.pivot(index=['g','family','scale','stratum','noise','scope','row','role','d'],columns='method',values='top_hit').reset_index()
    need(len(p)==1440 and not p.isna().any().any(),'paired cells')
    need((p.groupby(['g','noise','d','role']).size()==2).all(),'class weights')
    out=[];rng=np.random.default_rng(11)
    for (ns,scope),block in p.groupby(['noise','scope']):
        for kind in ['all','S1-S3','S4-S5']:
            w=block if kind=='all' else block[block.stratum==kind]
            by=w.groupby('g')
            n=len(by);idx=rng.integers(n,size=(2000,n))
            for m,b in [('B','A0'),('C10','B'),('B','Mask'),('B','Shuffle')]:
                delta=w[m]-w[b];unit=delta.groupby(w.g).mean().to_numpy()
                sim=unit[idx].mean(axis=1);low,high=np.percentile(sim,[2.5,97.5])
                out.append(dict(scope=scope,noise=ns,scale=kind,contrast=m+'-'+b,n_graph=n,n=len(w),
                    gain=int((delta>0).sum()),loss=int((delta<0).sum()),net=int(delta.sum()),equal_weight_diff=unit.mean(),lo=low,hi=high,draws=2000))
    table('evaluation/paired.csv',out)
    write(p,'evaluation/paired_keys')
def pairs(cases):
    both=[]
    for g in ('00','25'):
        v=load('adv/pair_'+g+'.npz');x=load('registry/'+g+'.npz')
        need(np.array_equal(v['A_count'],v['C_count']),'pair budget')
        for q in cases[(cases.g==g)&(cases.kind.isin(['healthy','single','pair']))].itertuples():
            truth={int(i) for i in (q.i,q.j) if i>=0}
            for k in ('A','C'):
                def get(s):return v[k+'_'+s][q.row]
                union=set(get('union'))-{-1};screen=set(get('screen'))-{-1}
                rate=get('d');who=get('top')
                need(len(union)<=3 and union<=screen,'pair selection')
                both.append(dict(g=g,row=q.row,pool=q.pool,noise=q.noise,kind=q.kind,route=k,n_pairs=get('count'),
                    signal=get('score'),in_screen=int(bool(truth) and truth<=screen),
                    proposed='|'.join(x['member_ids'][sorted(union)]),found=int(bool(truth) and truth<=union),
                    recovered=len(truth&union),extra=len(union-truth),refused=int(not union),ms=get('ms'),
                    d_a=rate[0],d_b=rate[1],first=who[0],second=who[1]))
    b=pd.DataFrame(both);write(b,'evaluation/pair_joint')
    h=b.groupby(['g','pool','noise','kind','route']).agg(n=('row','size'),tried=('n_pairs','sum'),screen=('in_screen','sum'),found=('found','sum'),recovered=('recovered','sum'),extra=('extra','sum'),refused=('refused','sum'),median_ms=('ms','median')).reset_index()
    h['pair_recall']=np.where(h.kind=='pair',h.recovered/(2*h.n),np.nan)
    write(h,'evaluation/pair_diagnostics')
