"""Verify the supplemental ledger without reopening S_half. No scoring input paths allowed."""
from scenarios import *
from assess import verify_sub
import pandas as pd
def csvfile(f):
    return pd.read_csv(D/f,encoding='utf-8-sig',low_memory=False,float_precision='round_trip')
def save_table(f,t):
    t.to_csv(H/(f+'.csv'),index=False,encoding='utf-8-sig')
def compare_raw(key,x,sub):
    # Cross-check GLS for the original repeat channel in sum and difference coordinates.
    obs=data('visible/'+key+'.npz');add=data('visible/'+key+'_repeat.npz')
    z=receive(key,x);ns,p=spec(key,x);t=flat(x,p,ns);rho=x['rho']
    shared=data(H/'predictions'/(key+'_shared.npz'))
    j=add['ix'];sel=add['action']
    row,load=np.array([q[:2] for q in actions(x)])[sel].T
    need(np.all(row<p) and np.all(load<2) and np.array_equal(sel,shared['action'][j]),'paired position')
    z1=z[j,2*row+load]
    z2=(add['current']-obs['baseline'][j,row,load])/(np.sqrt(2)*add['sigma'])
    u=(z1+z2)/np.sqrt(3);v=z1-z2
    e0=0.;eh=0.
    for start in range(0,len(j),64):
        sl=slice(start,start+64);ids=j[sl];s=len(ids);col=2*row[sl]+load[sl]
        a=np.arange(s)
        zz=np.column_stack((z[ids],v[sl]));zz[a,col]=u[sl]
        basis=np.tile(t,(s,1,1));basis[a,:,col]*=2/np.sqrt(3)
        b=zz[:,:-1]
        lo=np.einsum('bij,bj->bi',basis,b)
        den=np.einsum('bij,bij->bi',basis,basis)
        bound=.8/(1-.8*rho)
        amp=np.divide(lo,den,out=np.zeros_like(lo),where=den*bound**2>1e-14).clip(0,bound)
        h=amp/(1+rho*amp)
        res=b[:,None,:]-basis*amp[:,:,None]
        sq=np.einsum('bij,bij->bi',res,res)+v[sl,None]**2
        score=np.maximum(np.sum(zz*zz,axis=1)-np.min(sq,axis=1),0)
        e0=max(e0,np.max(np.abs(shared['score'][ids]-score)))
        for k,idx in enumerate(ids):
            order,ends=order_groups(np.sqrt(sq[k]),np.linalg.norm(zz[k]),3)
            size=max([0]+[n for n in ends if n<=3])
            top=shared['top'][idx]
            need(ends[0]==shared['group'][idx] and set(order[:size])==set(top[top>=0]),'sum-difference ranks')
            if size:eh=max(eh,np.max(abs(h[k,top[:size]]-shared['d'][idx,:size])))
    need(max(e0,eh)<1e-7,'GLS mismatch')
    return dict(key=key,triggered=len(j),max_score_error=e0,max_rate_error=eh)
def validate_outputs(a,sub):
    groups=a.groupby(['graph','noise','method'])
    checks=[];gls=[];old=[]
    for g,x,key,noise in batches():
        req=requests(key);gls.append(compare_raw(key,x,sub))
        z=data('visible/'+key+'.npz')
        for met in STRATEGIES:
            name=key+'_'+met;pred=data(H/'predictions'/(name+'.npz'))
            v=data(H/'observed'/(name+'.npz'))
            view(x,key,met,req[met],z,v,obj(H/'observed/index.json')['pins'][name])
            need(np.array_equal(pred['action'],req[met]),'requested action')
            if met.startswith('restricted') or met in ('repeat_only','random_shared'):
                need(not np.any(np.isin(v['action'],[i for i,act in enumerate(actions(x)) if act[2]=='new'])),'new point')
            if key.endswith('cal'):continue
            s=groups.get_group((g,noise,met)).sort_values('row')
            y=data('private/'+key+'.npz');i=y['i'];truth=(i>=0)
            need(np.array_equal(s.row,np.arange(len(i))+1) and np.array_equal(s.d,y['d']) and np.array_equal(s.rep,y['rep']),'case key')
            need(np.array_equal(s.member.fillna(-1).astype(int),np.where(truth,x['member_ids'][i].astype(int),-1)),'member')
            issued=(pred['alarm']==1)&(pred['group']==1)&(pred['refuse']==0)
            ok=truth&issued&(pred['top'][:,0]==i)
            covered=truth&(pred['alarm']==1)&(pred['refuse']==0)&np.any(pred['top']==i[:,None],axis=1)
            need(np.array_equal(s.alarm,pred['alarm']) and np.array_equal(s.hit,ok) and np.array_equal(s.top_hit,covered),'coverage')
            need(np.array_equal(s.estimate.fillna(0),np.where(issued,pred['d'][:,0],0.)),'amplitude')
            need(np.array_equal(s.action,req[met]) and np.array_equal(s.trigger,req[met]>=0),'action ledger')
            need(np.array_equal(s.improved,(s.predicted_total_error_mm<s.healthy_total_error_mm)&(s.predicted_delta_error_mm<s.healthy_delta_error_mm)),'holdout rule')
            need(not s.loc[~issued,'improved'].sum(),'healthy fallback')
            checks.append(dict(batch=key,method=met,rows=len(s),triggered=int(s.trigger.sum()),failed=int(s.failed.sum()),health=int((~truth).sum())))
            if met=='ignored':
                cut=obj('submitted/calibration.json')[g+'_'+noise+'_repeat']
                alarm=(pred['score']>cut)&(pred['gap']>tau(pred['d0']))
                old.append(dict(graph=g,noise=noise,repeat_cut=cut,wrong_old_cut_fa=int(sum(alarm&~truth)),health_n=int((~truth).sum())))
    table(H/'gls_verification.csv',gls);table(H/'cases_check.csv',checks)
    return pd.DataFrame(old)
def report(a,common,extra=()):
    g=a.groupby([*common,*extra],observed=True)
    r=g[['alarm','trigger','hit','top_hit','issued','valid','err05','wrong','refusal','failed','l1','improved','weak','top_gain','top_loss','top_net','hit_net','new_point','new_load','repeated','candidate_fits']].sum()
    r['n']=g.size();r['mae_on_hit']=g.error.mean()
    r['top_rate']=r.top_hit/r.n;r['hit_rate']=r.hit/r.n;r['valid_rate']=r.valid/r.n
    r['p50_ms']=g.ms.median();r['p95_ms']=g.ms.quantile(.95)
    return r.reset_index()
def evidence(sub):
    chain=obj(H/'events.json')['events']
    prev=None;paths=['01_first','02_repair','03_sensitivity']
    for j,f in enumerate(paths):
        file=H/'holdout'/(f+'.json')
        item=obj(file);need(item['previous_sha']==prev,'event chain')
        if j<2:need(item['event']==chain[j],'original event')
        prev=hashfile(file)
    need(item['submitted']==sub['submitted'] and item['index_sha']==hashfile(H/'predictions/index.json'),'supplement event')
    log=next((H/'logs').glob('grade_*.csv'));ev=read(log)
    actual={g:min(q['time'] for q in ev if q['path'].endswith(tag(g)+'/main_x.npz') and q['allowed']=='1') for g in G}
    need(chain[-1]['score_end']<item['submitted']<item['verified_before_open']<min(actual.values()),'sequence')
    need(len([e for e in ev if e['allowed']=='0'])==1 and all(e['path'].endswith('/feedback/holdout/checks.csv') for e in ev if e['allowed']=='0'),'grade log')
    need(hashfile(H/'original/assess_first.py')==obj(log.with_suffix('.json'))['code']['feedback/assess.py'],'archived assessor')
    for name in ('ask','reply','fit'):
        proc=next((H/'logs').glob(name+'_*.json'))
        st=obj(proc);need(st['ok'] and st['blocked']==0 and st['finished']<item['verified_before_open'],'isolated process')
    return dict(verified=now(),events=chain+[dict(item,first_logged_input_open=actual,score_log=log.stem)],last_sha=prev)
def main():
    sub=verify_sub();event=evidence(sub)
    a=csvfile('feedback/cases.csv.gz')
    need(len(a)==239616 and len(a.groupby(['graph','noise','method','row']))==len(a) and not a.failed.sum(),'count')
    previous=validate_outputs(a,sub)
    init=csvfile('cases.csv')
    init=init[init.noise.isin(['main','fixed'])&init.method.isin(['A','repeat','pick','random'])].copy()
    k=['graph','noise','row']
    origin=init[init.method=='A'].set_index(k)
    same=a.join(origin[['third_total_mm','third_delta_mm','trigger','weak']],on=k,rsuffix='_orig')
    for field in ('third_total_mm','third_delta_mm','trigger','weak'):
        need(np.array_equal(same[field],same[field+'_orig']),field)
    same=a.merge(init[init.method=='A'],on=k,suffixes=('','_base'),validate='many_to_one')
    same=same[(same.issued==0)&(same.issued_base==0)]
    need(np.array_equal(same.predicted_delta_error_mm,same.predicted_delta_error_mm_base),'fallback comparison')
    allrows=pd.concat([init,a],ignore_index=True)
    allrows=allrows.join(origin[['top_hit','hit']],on=k,rsuffix='_base')
    allrows['top_net']=allrows.top_hit-allrows.top_hit_base
    allrows['top_gain']=(allrows.top_net>0).astype(int);allrows['top_loss']=(allrows.top_net<0).astype(int)
    allrows['hit_net']=allrows.hit-allrows.hit_base
    for col,knd in [('new_point','new'),('new_load','load'),('repeated','repeat')]:
        allrows[col]=(allrows.kind==knd).astype(int)
    common=['graph','noise','method']
    health=report(allrows[allrows.scope=='healthy'],common)
    save_table('health',health)
    a1=allrows[allrows.scope!='healthy']
    full=report(a1,common,['scope'])
    full=full.merge(health[common+['n','alarm','trigger']].rename(columns=dict(n='health_n',alarm='fa',trigger='health_trigger')),on=common,validate='many_to_one')
    need(len(full)==104 and (full.health_n==512).all(),'summaries')
    save_table('sensitivity',full)
    save_table('nominal_only',full[full.method.isin(['nominal','nominal_random'])])
    save_table('measured_only',full[~full.method.isin(['nominal','nominal_random','ignored'])])
    save_table('triggered',report(allrows[allrows.trigger==1],common,['scope']))
    save_table('by_rate',report(a1,common,['scope','d']))
    save_table('by_role',report(a1,common,['scope','d','role']))
    a['located']=np.select([a.scope=='healthy',a.hit==1,a.wrong==1],['healthy','correct','wrong'],default='no_unique')
    third=a.groupby([*common,'scope','located','improved']).agg(n=('hit','size'),weak=('weak','sum'),kept_healthy=('kept_healthy','sum'),total_abs_mm=('predicted_total_error_mm','median'),delta_abs_mm=('predicted_delta_error_mm','median'),base_abs_mm=('healthy_delta_error_mm','median')).reset_index()
    need(third.n.sum()==len(a),'holdout coverage')
    save_table('third_cross',third)
    audit=obj(D.parent/'T02-B_Review/biases_and_fairness_audit.json')['reused_baseline_repeat_counterfactual']
    comparison=[]
    for g in G:
        for noise in ('main','fixed'):
            v=audit[g+'_'+noise];row=previous[(previous.graph==g)&(previous.noise==noise)].iloc[0].to_dict()
            need(row['wrong_old_cut_fa']==v['reused_naive_at_fresh_th_healthy_fa'],'old mismatch')
            for m,link in [('A','t02b_A'),('repeat','t02b_fresh_repeat'),('shared','reused_gls'),('ignored','reused_naive')]:
                t=full[(full.graph==g)&(full.noise==noise)&(full.method==m)]
                row[m+'_fa']=int(t.fa.iloc[0])
                if m in ('shared','ignored'):
                    need(abs(sub['thresholds'][g+'_'+noise+'_'+m]-v[link+'_threshold'])<1e-8,'threshold')
                    need(row[m+'_fa']==v[link+'_healthy_fa'],'false alarm')
                for scope in ('primary','strong'):
                    p=t[t.scope==scope].iloc[0]
                    for field in ('hit','top_hit'):
                        need(p[field]==v[link+'_'+scope][field],'reviewer vs recheck')
                        row[m+'_'+scope+'_'+field]=int(p[field])
            comparison.append(row)
    table(H/'covariance.csv',comparison)
    event.update(cases=hashfile(H/'cases.csv.gz'),rows=len(a),original_control=hashfile('validation/third.csv'),initial_matches=len(same))
    dump(H/'verification.json',event)
    print(len(a),len(full),len(same))
    return event
