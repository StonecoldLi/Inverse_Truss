"""Offline reconciliation only. No model loading, training, inference or third response."""
from common import *
import numpy as np
import pandas as pd
import math
from create import FE
from initial import valid
from separate import source
from observations import fitting,inference,standard
from report import valid_estimate

def prior_source():
    if not (D/'revision/prior.json').exists():return None
    return obj('revision/prior.json')['files']['neural.py']

def get(k):
    return pd.read_csv(k+'.csv',encoding='utf-8-sig',low_memory=False,float_precision='round_trip',
        dtype={c:str for c in ('g','graph','member','member2','first','top','screen','predicted_top')})
def export(k,df):
    df.to_csv(path('checks/'+k+'.csv'),index=False,encoding='utf-8-sig')
def verify(b,msg):
    need(np.all(b),msg)

def inputs(c):
    from collections import Counter
    steps=read('nn/train.csv')
    need(len(steps)==100 and [int(t['step']) for t in steps]==list(range(1,101)),'100')
    need(Counter(t['graph'] for t in steps)==Counter({g:4 for g in ids(25)}),'batches')
    tr=obj('nn/trained.json')
    need(tr['seed']==11 and tr['trained_steps']==tr['optimizer_steps_min']==tr['optimizer_steps_max']==100 and
         tr['model']==hashfile('nn/model.pt') and tr['source'] in (hashfile('neural.py'),prior_source()),'one trial')
    copies=get('zero_selftest')
    need(len(copies)==25 and copies.zero.sum()==25 and copies.used.sum()==0,'T01')
    split=get('split')
    for k in ('parent','project_id','geometry_id','g'):need(split[k].nunique()==55,k)
    excl={(v['tag'],v['member']) for v in read('exclude.csv')}
    need(len(excl)==75 and not excl.intersection((v.tag,j) for v in c.itertuples() for j in (v.member,v.member2)),'legacy')
    for k in ('baseline_id','innovation_id','group'):
        verify(c[c.noise!='clean'].groupby(k)[['g','pool','fold','group']].nunique()<=1,k)
    q=c[(c.kind=='single')&(c.pool=='dev')]
    verify(q.groupby(['g','role','noise','d']).size()==2,'dev cells')
    need(len(q)==1440 and q.groupby(['g','member']).ngroups==180,'dev selection')
    verify(q.groupby(['g','member'])['innovation_id'].nunique()==1,'same innovation')
    verify(q.groupby(['g','member','noise']).d.nunique()==4,'same rods')
    singles=c[(c.pool!='dev')&(c.kind=='single')]
    need(len(singles)==2250 and singles.groupby(['g','member']).ngroups==750 and singles.d.between(.01,.4).all(),'train rates')
    verify(singles.groupby(['g','member']).pool.nunique()==1,'holdout')
    src=c[c.kind.isin(['healthy','single'])&(c.pool!='dev')]
    der=c[c.kind=='bias']
    joined=der.merge(src,on=['g','group','source','pool','fold','i','d','baseline_id','innovation_id'],validate='many_to_one')
    need(len(joined)==len(der)==900 and der.groupby(['effect','i'],dropna=False).size().sum()==900,'derived')
    audits=[];records=[];draws=[];strict=[];probe=[]
    for g,block in c.groupby('g'):
        x=load('registry/'+g+'.npz');v=load(source('visible/'+g+'.npz'))
        observed=valid(x,v)
        need(np.array_equal(block.row,np.arange(len(observed))),g)
        delta=v['current']-v['baseline']
        fn='replay/'+g+'.npz'
        w=inference(g,x)
        z=standard(w)
        need(w['delta_mm'].tobytes()==delta.tobytes() and np.array_equal(w['sigma_mm'],v['sigma']),'replay')
        need(z.tobytes()==observed.tobytes() and w['valid'].all() and
            w['delta_mm'].astype('f4').tobytes()==np.where(w['valid'],delta,0.).astype('f4').tobytes(),g)
        obs=block[block.noise!='clean']
        ids0=[sha(z[j].tobytes()) for j in obs.row]
        net=load('nn/'+g+'.npz')
        if int(g)<25:
            fit=load(source('fit/'+g+'.npz'))
            public,labels=fitting(g,x)
            for k in labels:need(np.array_equal(labels[k],fit[k]),(g,k))
            need(public['delta_mm'].tobytes()==(fit['current']-fit['baseline']).tobytes() and
                 np.array_equal(public['sigma_mm'],fit['sigma']) and public['valid'].all(),'training deltas')
            sub=block[(block.pool=='fit')&block.kind.isin(['healthy','single'])]
            sel=sub.row.tolist()+block[block.kind=='clean'].row.tolist()
            need(len(sub)==80 and len(sel)==81 and np.array_equal(fit['ix'],np.arange(80)),g)
            for k in v:need(np.array_equal(fit[k],v[k][sel]),(g,k))
            for k in ['i','d']:need(np.array_equal(sub[k].to_numpy(),fit[k]),(g,k))
            for t in steps:
                if t['graph']!=g:continue
                ix=list(map(int,t['fit_indices'].split('|')))
                need(len(set(ix))==len(ix)==4 and min(ix)>=0 and max(ix)<80 and (fit['i'][ix]<0).sum()==1,'step')
                draws.extend(dict(step=t['step'],g=g,fit_index=i,row=sel[i],kind=sub.iloc[i].kind) for i in ix)
        fe=FE(x,x['fixed'])
        worst=0.;diff=0.;pair_cache={}
        for u in obs.itertuples():
            j=u.row;s=v['sigma'][j]
            eps=np.random.default_rng([11,int(g),u.stream]).standard_normal((2,len(x['pick']),2))
            need(sha(eps.tobytes())==u.innovation_id and sha(v['baseline'][j].tobytes())==u.baseline_id,g)
            need(np.array_equal(v['baseline'][j],x['base']+s*eps[0]) and not np.array_equal(eps[0],eps[1]),'noise')
            pre=('alt_' if u.pool=='fit' else 'unseen_') if u.effect=='support' else ''
            y=x[pre+'base'].copy()
            if u.i>=0:
                need(x['member_ids'][u.i]==u.member,(g,j))
                if u.j>=0:
                    need(x['member_ids'][u.j]==u.member2 and u.i!=u.j,'pair')
                    if u.group not in pair_cache:pair_cache[u.group]=fe.direct([u.i,u.j],[u.d,u.d2])
                    y=pair_cache[u.group].copy()
                else:y+=x[pre+'T'][u.i]*u.d/(1-x[pre+'rho'][u.i]*u.d)
            sign=np.array([1,-1])*u.load_or_drift_sign
            if u.effect=='load':y*=1+.05*sign
            if u.effect=='drift':y+=2*s*sign
            worst=max(worst,float(np.max(abs(v['current'][j]-(y+s*eps[1])))))
            if u.kind=='single' and u.pool=='dev':
                # Truth only here, once all predictions have been bound. No offline features exported to replay.
                strength=np.linalg.norm((y-x['base'])/(np.sqrt(2)*s))
                row=dict(g=g,row=j,noise=u.noise,member=u.member,d=u.d,scope='primary' if u.d<.5 else 'strong',
                         true_norm=strength,points=len(x['pick']),rods=len(x['rho']))
                for m in ('B','BX','Bplus','Mask','Shuffle'):
                    logit=net[m+'_logits'][j].astype(float)
                    tol=1.e-7+1.e-10*np.max(abs(logit))
                    row[m+'_min_rank']=1+int(np.count_nonzero(logit>logit[u.i]+tol))
                    row[m+'_max_rank']=int(np.count_nonzero(logit>=logit[u.i]-tol))
                for m in ('Mask','Shuffle'):
                    row[m+'_abs_change']=abs(float(net[m+'_score'][j])-float(net['B_score'][j]))
                records.append(row)
        need(worst<1e-7 and (np.linalg.norm(z[obs.row],axis=(1,2))>0).all(),g)
        for ns,ix in obs.groupby('noise'):
            a=net['Mask_score'][ix.row]
            need(np.all(a==a[0]),'mask')
        audits.append(dict(g=g,noisy=len(obs),bitwise_replay=len(block),distinct_normalized_delta=len(set(ids0)),
                      pairs_reassembled=len(pair_cache),max_current_error_mm=worst,replay_sha=hashfile(fn)))
    export('replay',pd.DataFrame(audits));export('draws',pd.DataFrame(draws))
    for pool in ('dev','fit','held'):
        for noise in ('main','fixed') if pool=='dev' else ('main',):
            b=c[(c.pool==pool)&(c.noise==noise)&(c.kind.isin(['healthy','single']))&(c.d.isin([0.,.1,.25]))].copy()
            b['multiplicity']=b.groupby('baseline_id').row.transform('size')
            probe.append(dict(pool=pool,noise=noise,n=len(b),healthy=sum(b.i<0),single=sum(b.i>=0),
                distinct_baselines=b.baseline_id.nunique(),count_probe_correct=sum((b.multiplicity>1)==(b.i>=0))))
    export('batch_probe',pd.DataFrame(probe))
    diag=pd.DataFrame(records)
    export('offline_only',diag)
    return diag

def results(c,a,diag):
    need(len(a)==47252 and not a.duplicated(['g','row','method']).any(),'score rows')
    for m,b in a.groupby('method'):
        u=c if m!='A1' else c[c.pool!='dev']
        common=['g','row','i','d','j','d2','baseline_id','innovation_id','fold','kind','pool','noise','loads']
        need(len(b)==len(u)==len(u.merge(b,on=common,validate='one_to_one')),m)
    verify(a.valid==valid_estimate(a.hit,a.rate),'valid estimate')
    verify(~a.err05|a.valid,'small errors must be valid')
    a=a[a.noise!='clean'].copy()
    cal=get('evaluation/calibration_keys')
    key=['db','method','noise','cal_fold']; ck=[]
    for q in get('evaluation/thresholds').itertuples():
        b=a[(a.db==q.db)&(a.method==q.method)&(a.noise==q.noise)]
        h=b[(b.kind=='healthy')&(b.pool!='fit')&(b.fold==q.cal_fold)]
        e=b[b.fold==q.eval_fold]
        saved=cal[(cal.db==q.db)&(cal.method==q.method)&(cal.noise==q.noise)&(cal.cal_fold==q.cal_fold)]
        need(len(h)==len(saved)==q.cal_n and len(h.merge(saved,on=['g','row','score','baseline_id'],validate='one_to_one'))==q.cal_n,'keys')
        rank=math.ceil(.95*(1+len(h)))
        need(q.eval_fold==(q.cal_fold-1)%3 and rank==q.rank and np.sort(h.score)[rank-1]==q.cut and (e.cut==q.cut).all(),'cut')
        row=dict(db=q.db,method=q.method,noise=q.noise,eval_fold=q.eval_fold,healthy_n=len(h),eval_n=len(e),rank=rank)
        for k in ('g','parent','baseline_id','innovation_id'):
            row['shared_'+k]=len(set(h[k])&set(e[k]));need(row['shared_'+k]==0,'overlap')
        ck.append(row)
    need(len(ck)==66 and sum(i['eval_n'] for i in ck)==len(a),'thresholds')
    export('calibration',pd.DataFrame(ck))
    verify(a.alarm==((a.score>a.cut)&(a.tol_ok==1)),'alarm')
    raw=[]
    for u in a.fillna({'top':'','first':'','predicted_top':''}).itertuples():
        order=set(u.top.split('|'))-{''}
        actual={k for k in (u.member,u.member2) if pd.notna(k)}
        issued=order if u.alarm and not u.refusal else set()
        need(len(order)<=3 and set(u.predicted_top.split('|'))-{''}==issued and len(issued&actual)==u.recovered
             and bool(actual and actual<=issued)==u.top_hit and len(issued-actual)==u.extra and
             bool(u.alarm and u.group_n==1 and len(actual)==1 and u.first in actual)==u.hit,(u.g,u.row,u.method))
        raw.append(int(bool(actual) and actual<=order))
    a['prealarm']=raw
    r=get('results');checks=[]
    for u in r.itertuples():
        sub=a[(a.method==u.method)&(a.pool==u.pool)&(a.noise==u.noise)]
        t=sub[sub.target&(sub.scope==u.scope)]
        h=sub[~sub.target&(sub.scope==('healthy' if u.reference=='nominal' else u.reference))]
        need(len(t)==u.n and len(h)==u.health_n and h.alarm.sum()==u.false_alarm and
             all(t[k].sum()==getattr(u,k) for k in ('alarm','hit','top_hit','wrong','refusal','failed','recovered','extra','valid','err05')),'counts')
        checks.append(dict(pool=u.pool,noise=u.noise,scope=u.scope,method=u.method,health=len(h),false_alarm=u.false_alarm,
            n=len(t),alarm=u.alarm,raw_top3=t.prealarm.sum(),first=u.hit,top3=u.top_hit,top3_after_alarm=u.top_after_alarm,
            top3_all=u.top_hit_rate,valid=u.valid,valid_rate=u.valid_rate,err05=u.err05,wrong=u.wrong,refusal=u.refusal,failed=u.failed,screen_hits=u.screen_hits,
            median_ms=u.median_ms,p95_ms=u.p95_ms))
    export('decision',pd.DataFrame(checks))
    signal=[]
    for (ns,scope),b in diag.groupby(['noise','scope']):
        d=a[(a.pool=='dev')&(a.noise==ns)&(a.scope==scope)].merge(b,on=['g','row','noise','scope','member','d'],validate='many_to_one')
        for m,t in d.groupby('method'):
            signal.append(dict(noise=ns,scope=scope,method=m,n=len(t),true_norm_le1=int((t.true_norm<=1).sum()),true_norm_median=t.true_norm.median(),
              median_rank_upper=t[m+'_max_rank'].median() if m+'_max_rank' in t else None,prealarm_top3=t.prealarm.sum(),
              alarm=t.alarm.sum(),top3=t.top_hit.sum(),median_score_shift_vs_B=t[m+'_abs_change'].median() if m+'_abs_change' in t else None,
              random_three_expectation=float(sum(3/t.rods)),candidates=int(t.candidates.sum())))
    export('signal',pd.DataFrame(signal))
    return dict(scores=len(a),calibrations=len(ck),summary_rows=len(r),missing=int(a.failed.sum()))

def main():
    cfg=obj('config.json');p=obj('pins.json');sub=obj('evaluation/submission.json')
    need(hashfile('plan.md')==cfg['plan'] and hashfile('split.csv')==cfg['split'],'frozen inputs')
    need(len(p)==135 and len(sub['files'])==192 and sub['inputs']==hashfile('pins.json'),'bindings')
    for k,h in {**p,**sub['files']}.items():need(h==hashfile(source(k)),k)
    bindings=obj('delta_pins.json')
    need(bindings['raw_pin']==hashfile('pins.json') and len(bindings['files'])==185,'delta archive')
    for k,h in bindings['files'].items():need(h==hashfile(k),k)
    for name,n,col in [('controls/clean',25,'unique_hit'),('controls/reject',330,'rejected'),('grad/directions',2700,'passed'),('grad/supports',75,'passed')]:
        z=get(name);need(len(z)==n and (z[col]==1).all(),name)
    blind=get('controls/blind')
    need(len(blind)==36 and blind.member.nunique()==18 and max(blind.D0)<1e-7 and blind.unique_hit.sum()==0,'blind')
    need(len(get('grad/unstable'))==25 and len(get('private/direct'))==3031,'support')
    m=get('nn/clean_mapping')
    need(len(m)==75 and (m.exact_loss<m.wrong_rod_loss).all() and (m.exact_loss<m.wrong_rate_loss).all(),'mapping')
    for t in ('before','after'):
        e=get('nn/equivariance_'+t)
        need(len(e)==225 and max(e.max_error)<=1e-5,'equivariance')
    v=get('nn/gradient');need(len(v)==8 and (v.error<=1e-5*(1+abs(v.analytical))).all(),'gradient')
    s=get('nn/S5');need(len(s)==3 and s.optimizer_steps.sum()==0 and (s.edges==3800).all() and (s.nodes==991).all(),'s5')
    t=get('c10/truncation');verify(t.physical_nonempty==t.physical_same,'a0');verify(t.c_covers_A_first==t.c_same_when_in,'c10')
    u=get('adv/profile_check');need(len(u)==16 and max(u.abs_error)<1e-7,'a1')
    u=get('adv/diagnostic');need(len(u)==2 and max(u.max_abs_d_error)<1e-5 and u.grid_predictions.sum()==372384,'pair')
    c=get('private/cases')
    diag=inputs(c)
    out=results(c,get('evaluation/cases'),diag)
    out.update(verified_files=327,graphs=55,trial_updates=100,synthetic_updates=0,rows=len(c))
    out['delta_files']=185
    if (D/'revision/prior.json').exists():
        from reconciliation import reconcile
        out.update(reconcile(c,get('evaluation/cases')))
    dump('checks/validation.json',out)
    return out
