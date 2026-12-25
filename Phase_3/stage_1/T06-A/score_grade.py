"""Read completed submissions once, recalculate original-fold decisions and paired summaries."""
import sys,os,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('preparation',R/'score_prepare.py');prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
from collections import defaultdict
from scipy.special import expit
import numpy as np,psutil,time,threadpoolctl,hashlib,json,csv,tempfile,shutil
A=R.parent;B=A/'T04-B';T=A/'T04-A';rows=prep.rows;tab=prep.tab;get=prep.get;one=prep.one
def assertion(v): 
    if not v:raise ValueError('integrity condition not met')
def close(a,b,tol=1.e-8):
    if a=='' or b=='':assert a==b,(a,b)
    else:assert abs(float(a)-float(b))<=tol*(1+abs(float(b))),(a,b)
def exactset(routing,answer,cut,model):
    assertion(routing[int(answer['g'])]==int(answer['fold'])==model['fold'])
    assertion(float(answer['cut'])==cut==model['cuts']['geo10'])
    assertion(float(answer['q_cut'])==model['q_cut'] and int(answer['extra_reads'])==0)
def checks(run):
    failures=[]
    def expect(label,f):
        try:f()
        except (ValueError,FileExistsError):failures.append(label)
        else:raise RuntimeError(label)
    with tempfile.TemporaryDirectory(dir=R) as tmp:
        x=Path(tmp)
        expect('early grading',lambda:prep.ready(x))
        for n in ['answers.csv','binding.json']:shutil.copyfile(run/n,x/n)
        expect('auxiliary failed after first table',lambda:prep.ready(x))
        shutil.copyfile(run/'aux.json',x/'aux.json')
        expect('interrupted before receipt',lambda:prep.ready(x))
        rec=get(run/'receipt.json');one(x/'receipt.json',dict(rec,exit=1))
        expect('nonzero exit',lambda:prep.ready(x))
        expect('duplicate receipt',lambda:one(x/'receipt.json',rec))
        expect('duplicate table',lambda:tab(x/'answers.csv',[dict(x=1)]))
        (x/'receipt.json').write_text(json.dumps(rec),encoding='utf8')
        with (x/'answers.csv').open('ab') as fp:fp.write(b'!')
        expect('wrong digest',lambda:prep.ready(x))
        (x/'answers.csv').unlink()
        expect('missing',lambda:prep.ready(x))
    return failures
def grade(run):
    t0=time.perf_counter();receipt=prep.ready(run);assert not receipt['pilot']
    digest=prep.sha(run/'receipt.json')
    start=prep.now();assert start>receipt['at'];np.ones(2)@np.ones(2);before=threadpoolctl.threadpool_info()
    assert all(t['num_threads']==1 for t in before)
    ids=lambda r:(int(r['g']),int(r['row']))
    key=lambda r:ids(r)+(r['condition'],)
    srclist=[B/f for f in ['freeze.json','split.csv','oof.csv','cases.csv','thresholds.csv','results.csv','paired.csv','reliability/brier.csv']]
    srclist.extend([T/'truth.csv',T/'cases.csv'])
    journal={q.relative_to(A).as_posix():prep.sha(q) for q in srclist}
    F=get(B/'freeze.json')['models'];routing={int(a['g']):int(a['fold']) for a in rows(B/'split.csv')}
    truth={ids(r):r for r in rows(T/'truth.csv')};old={key(r):r for r in rows(T/'cases.csv') if r['method']=='A0'}
    refs={key(r):r for r in rows(B/'oof.csv')};past={key(r):r for r in rows(B/'cases.csv')}
    results={key(r):r for r in rows(run/'answers.csv')};assert len(results)==7200 and set(results)==set(refs)==set(past)
    flags=checks(run)
    for g in routing:
        r=next(v for (h,i,c),v in results.items() if h==g);m=F[routing[g]]
        exactset(routing,r,m['cuts']['geo10'],m)
        for bad in [dict(fold=(m['fold']+1)%3),dict(cut=float(r['cut'])+.1),dict(extra_reads=1),dict(q_cut=float(r['q_cut'])+.1)]:
            try:exactset(routing,dict(r,**bad),m['cuts']['geo10'],m)
            except ValueError:pass
            else:raise ValueError('route error not caught')
    records=[];eligible=defaultdict(list);series=[];deltas=[]
    for (g,i,c),r in sorted(results.items()):
        ref=refs[g,i,c];case=past[g,i,c];base=old[g,i,c];t=truth[g,i]
        m=F[routing[g]]
        exactset(routing,r,m['cuts']['geo10'],m)
        for k in ['top','first','final_top','final_first','group_n','tol_ok','alarm','issued','refusal','failed','emit']:
            assert ref[k]==r[k],(g,i,c,k,ref[k],r[k])
        for k in ['score','rate','lo','hi','logit_d','logit_in','cal_d','cal_in','cal_joint_in','cal_joint_out','cal_restricted','prob']:
            close(r[k],ref[k])
        deltas.append(abs(float(r['score'])-float(ref['score'])))
        target={t['member'+a]:float(t['d'+a]) for a in ('','2') if t['member'+a]}
        terms=[t['scope']]
        if t['scope'] in ['primary','strong']:terms+=['d'+str(round(100*float(t['d'])))]
        if c=='geo10' and t['scope']=='primary':eligible[int(r['fold'])].append(float(r['logit_in']))
        for prefix,cut in [('',m['cuts']['geo10']),('matched_',m['cuts'][c])]:
            alarm=int(float(r['score'])>cut and int(r['tol_ok']) and not int(r['failed']))
            n=int(r['group_n'])
            refusal=int((n==0 or alarm and (n>3 or not r['top'])) or alarm and float(r['cal_in'])<m['q_cut'])
            issued=int(alarm and not refusal and n==1 and r['first']!='')
            sent=set(r['top'].split('|')) if alarm and not refusal else set()
            assert len(sent)<=3
            pick=r['first'] if issued else ''
            hit=int(bool(pick) and {pick}==set(target));L1=sum(target.values())
            if pick:L1+=abs(float(r['rate'])-target.get(pick,0))-target.get(pick,0)
            v=dict(alarm=alarm,refusal=refusal,issued=issued,top_hit=int(bool(target) and set(target)<=sent),hit=hit,
                wrong=int(bool(pick) and pick not in target),l1=L1,recovered=len(set(target)&sent),extra=len(sent-set(target)),
                covered=int(hit and float(r['lo'])<=target[pick]<=float(r['hi'])) if len(target)==1 else '')
            for k,z in v.items():close(case[prefix+k],z);r[prefix+k]=z
        r['raw_top']=int(bool(target) and set(target)<=set(r['top'].split('|')))
        r['scopes']=terms
        for k in ['alarm','top_hit','refusal','issued','hit']:r['old_'+k]=int(base[k])
        records.append(dict(g=g,row=i,condition=c,scope=t['scope'],fold=routing[g],**{k:r[k] for k in ['alarm','refusal','raw_top','top_hit','hit','covered','l1','matched_alarm','matched_top_hit','matched_hit','matched_l1','matched_refusal']}))
    for a in rows(B/'thresholds.csv'):
        c=a['condition'];f=int(a['fold']);m=F[f];q=m['q'];x=sorted(expit(q['a']*np.array(eligible[(f+2)%3])+q['b']))
        h=sorted(float(r['score']) for (g,i,k),r in results.items() if k==c and routing[g]==(f+1)%3 and truth[g,i]['scope']=='healthy')
        assert len(h)==len(x)==120
        close(x[5],m['q_cut']);close(h[114],m['cuts'][c]);close(h[114],a['cut']);close(x[5],a['q_cut'])
        series.append(dict(fold=f,condition=c,fit_n=len(x),health_n=len(h),q6=x[5],h115=h[114]))
    def sample(a):
        return [r for (g,i,c),r in results.items() if c==a['condition'] and a['scope'] in r['scopes']]
    group=[]
    for a in rows(B/'results.csv'):
        z=sample(a);m='' if a['policy']=='frozen' else 'matched_'
        b=dict(condition=a['condition'],scope=a['scope'],policy=a['policy'],n=len(z));close(b['n'],a['n'])
        for k in ['raw_top','alarm','refusal','issued','top_hit','hit','covered','l1','extra','recovered','wrong']:
            col='l1_sum' if k=='l1' else k
            item=('' if k=='raw_top' else m)+k
            b[col]=sum(float(r[item] or 0.) for r in z) if a[col] else ''
            close(b[col],a[col])
        group.append(b)
    pair=[]
    for a in rows(B/'paired.csv'):
        k=a['metric'];z=sample(a);orig=a['condition']=='geo10'
        b1,b2=('old_','') if orig else ('','matched_')
        left=np.array([int(r[b1+k]) for r in z]);right=np.array([int(r[b2+k]) for r in z])
        b=dict(condition=a['condition'],scope=a['scope'],metric=k,comparison=a['comparison'],n=len(z),before=left.sum(),after=right.sum(),
               gains=sum(right>left),losses=sum(right<left),delta=(right-left).mean())
        per=defaultdict(list)
        for r,v in zip(z,right-left):per[int(r['g'])].append(v)
        mask=np.random.default_rng(11).integers(30,size=(2000,30))
        b['lo'],b['hi']=np.percentile(np.array([np.mean(per[g]) for g in sorted(per)])[mask].mean(1),[2.5,97.5])
        for k1 in ['n','before','after','gains','losses','delta','lo','hi']:close(a[k1],b[k1])
        pair.append(b)
    metrics=[]
    types={'damage':'d','in_joint':'joint_in','out_joint':'joint_out','in_given_damage':'in','out_given_damage':'out_given_d','damage_restricted':'restricted'}
    for a in rows(B/'reliability/brier.csv'):
        e=a['event'];pick=[]
        for (g,j,c),r in results.items():
            if c!='geo10' or not (a['scope'] in r['scopes'] or 'healthy' in r['scopes']):continue
            h='healthy' in r['scopes'];inside=r['raw_top']==1
            if e.endswith('given_damage') and h:continue
            if e=='damage_restricted' and not (h or inside):continue
            y=int(not h if e=='damage' else (not h and not inside) if e.startswith('out') else inside)
            pick.append((y,*(float(r[v+'_'+types[e]]) for v in ['raw','cal'])))
        obs,raw,cal=np.array(pick).T
        b=dict(scope=a['scope'],event=e,n=len(pick),positive=sum(obs),raw_brier=np.mean((raw-obs)**2),cal_brier=np.mean((cal-obs)**2))
        for k in ['n','positive','raw_brier','cal_brier']:close(b[k],a[k])
        metrics.append(b)
    assert list(map(len,[series,group,pair,metrics]))==[18,88,186,36]
    assert all(prep.sha(A/k)==v for k,v in journal.items())
    assert prep.sha(run/'receipt.json')==digest
    after=threadpoolctl.threadpool_info();assert all(t['num_threads']==1 for t in after)
    dst=run/('verification_'+str(time.time_ns()));dst.mkdir()
    for f,ls in [('rows',records),('lines',series),('counts',group),('pairs',pair),('events',metrics)]:tab(dst/(f+'.csv'),ls)
    one(dst/'verified.json',dict(start=start,finish=prep.now(),n=len(records),maxscore=max(deltas),lines=len(series),groups=len(group),pairs=len(pair),events=len(metrics),
        negative=flags,bad_bindings=120,receipt=digest,input=journal,script=prep.sha(Path(__file__)),seconds=time.perf_counter()-t0,
        outputs={f.name:prep.sha(f) for f in dst.glob('*.csv')},before=before,after=after,peak_mib=psutil.Process().memory_info().peak_wset/2**20))
    print('verified',dst.name,len(records),max(deltas))
if __name__=='__main__':
    assert sys.flags.isolated and __debug__
    run=R/sys.argv[1]
    assert run.resolve().parent==R and run.name.startswith('dev_')
    grade(run)
