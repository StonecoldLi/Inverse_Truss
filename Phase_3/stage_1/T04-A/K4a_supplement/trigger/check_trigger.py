"""K4a execution-side retrospective trigger verification; replay only. No model fitting."""
from pathlib import Path
import os,sys,hashlib,datetime,time,traceback,csv,json,io,platform
from collections import Counter,defaultdict
assert __debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[n]='1'
import numpy as np,psutil,threadpoolctl
D=Path(__file__).resolve().parent
T=D.parents[1]
A='action/run01/'
V='revision/tables/trigger_'
G=list(range(25,55))
S=['healthy','primary','strong','pair']
P=['independent','shared','restricted']
arms=[p+'_'+a for p in P for a in ['active','random','repeat']]
allow={'manifest.csv','revision/index.csv','truth.csv','split.csv','layout.csv','action/audit01/archive.csv'}
allow.update(A+x+'.csv' for x in ['requests','revealed','predictions','cases','thresholds','summary','paired'])
allow.update(V+x+'.csv' for x in ['keys','cuts','summary','pairs'])
now=lambda:datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
t=time.perf_counter()
log=[];pins={};meta=dict(command=[sys.executable,'-I','-B','check_trigger.py'],start=now(),cpu=platform.processor(),python=sys.version,numpy=np.__version__,before=threadpoolctl.threadpool_info(),inputs={},outputs={},ok=False)
L=D/'logs';L.mkdir(exist_ok=True)
rpath=L/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
def guard(name,args):
    if name!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    write=bool(args[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_TRUNC))
    if not write and T.parents[2] not in p.parents:return
    approved=(D in p.parents) or (not write and T in p.parents and p.relative_to(T).as_posix() in allow)
    log.append([now(),p.relative_to(T).as_posix() if T in p.parents else str(p),int(write),int(approved)])
    if not approved:raise PermissionError(p)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(name):
    b=(T/name).read_bytes()
    h=sha(b)
    if name in allow:assert h==pins[name],name
    meta['inputs'][name]=h
    return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def save(name,items,cols=None):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=cols or list(items[0]),lineterminator='\n')
    w.writeheader();w.writerows(items)
    raw=buf.getvalue().encode('utf-8-sig')
    p=D/(name+'.csv')
    if p.exists():assert p.read_bytes()==raw,p
    else:
        with p.open('xb') as f:f.write(raw)
    meta['outputs'][p.name]=sha(raw)
def dim(r):return (int(r['g']),int(r['row']))
def arm(r):return 'base' if r['permission']=='base' else r['permission']+'_'+r['strategy']
def key(k):return str(k[0])+'r'+str(k[1])
def index(rows,fn):
    out={fn(r):r for r in rows}
    assert len(rows)==len(out)
    return out
def evaluate(x,t,cut):
    truth={t['member'],t['member2']}-{''}
    top=set(x['top'].split('|'))-{''}
    group=int(x['group_n'])
    assert len(top)<=3 and x['failed']=='0'
    above=float(x['score'])>cut
    alarm=above and x['tol_ok']=='1'
    refusal=group==0 or (alarm and (group>3 or not top))
    offered=top if alarm and not refusal else set()
    issued=bool(offered and group==1 and x['first'])
    correct=issued and truth=={x['first']}
    return dict(above=int(above),tol_ok=int(x['tol_ok']),alarm=int(alarm),raw_top=int(bool(truth) and truth<=top),
        top_hit=int(bool(truth) and truth<=offered),hit=int(correct),wrong=int(bool(truth) and issued and not correct),
        issued=int(issued),refusal=int(refusal),failed=0,recovered=len(truth&offered),extra=len(offered-truth),top_n=len(offered))
def main():
    pins.update({'manifest.csv':'ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf',
        'revision/index.csv':'170d5d6528889dc01beb97a32295b04565325e436ca98361e4c5dfb9d6f02f09'})
    for f in ['manifest.csv','revision/index.csv']:pins.update({r['file']:r['sha256'] for r in read(f) if r['file'] in allow})
    for name in ['check_trigger.py','plan.md']:meta['inputs'][name]=sha((D/name).read_bytes())
    truth=index(read('truth.csv'),dim);keys=sorted(truth)
    split={int(x['g']):x for x in read('split.csv')}
    fold=lambda k:int(split[k[0]]['fold'])
    assert len(keys)==1200 and sorted(split)==G and len(set(v['parent'] for v in split.values()))==30
    assert all(str(fold(k))==truth[k]['fold'] for k in keys)
    cell=Counter((g,x['scope'],x['role'],x['d']) for (g,j),x in truth.items() if x['scope'] in ['primary','strong'])
    assert len(cell)==360 and set(cell.values())=={2}
    byscope={s:[k for k in keys if truth[k]['scope']==s] for s in S}
    for s,z in byscope.items():assert Counter(k[0] for k in z)=={g:4 if s=='pair' else 12 for g in G}
    health={f:[k for k in byscope['healthy'] if fold(k)==f] for f in range(3)}
    assert all(len(z)==120 and len({k[0] for k in z})==10 for z in health.values())
    pos={(int(x['g']),int(x['rank'])-1):x['geo'] for x in read('layout.csv')}
    pred=index(read(A+'predictions.csv'),lambda r:(arm(r),dim(r)))
    req=index(read(A+'requests.csv'),lambda r:(arm(r),dim(r)))
    rev=index(read(A+'revealed.csv'),lambda r:(arm(r),dim(r)))
    assert len(pred)==12000 and len(rev)==len(req)==10800
    b={k:pred['base',k] for k in keys}
    def use(k,gate):return b[k]['tol_ok']=='1' and float(b[k]['score'])>gate
    refarchives=index(read('action/audit01/archive.csv'),lambda r:(int(r['g']),r['permission']))
    for g in G:
        p,n=map(int,[split[g]['p'],split[g]['free_z']]);q=(n+4)//5
        for per,a in zip(['base']+P,[2*p,n+2*p,n+p,q+p]):assert int(refarchives[g,per]['total'])==a
    for (a,k),x in rev.items():
        assert all(x[f]==v for f,v in req[a,k].items())
        assert int(x['trigger'])==int(pred[a,k]['trigger'])==use(k,4)
        if not use(k,4):
            assert x['node']==x['extra_delta']=='' and x['index']=='-1'
            assert all(pred[a,k][f]==b[k][f] for f in ('score','top','first','group_n','tol_ok'))
            continue
        g=k[0];p,n=map(int,[split[g]['p'],split[g]['free_z']])
        per,st=a.split('_')
        first,last=(0,p) if st=='repeat' else (p,(n+4)//5 if per=='restricted' else n)
        i=int(x['index'])
        assert first<=i<last and last-first==int(x['pool']) and x['node']==pos[g,i]
        assert int(x['shared'])==(st=='repeat' and per!='independent') and np.isfinite(float(x['extra_delta']))
    assert sum(int(x['trigger']) for x in rev.values())==8739
    gates=[];sources=[];allkeys=[];u={};counts=Counter();cutmap={}
    for name,order in [('original',0),('q85',102),('q90',108)]:
        for a in (['base'] if not order else [])+arms:
            u[a,name]={}
            for f in range(3):
                f2=(f+2)%3;f1=(f+1)%3
                gate=4. if not order else sorted(float(b[k]['score']) for k in health[f2])[order-1]
                assert gate>=4.
                def action(k):return a!='base' and use(k,gate)
                def choose(k):
                    if action(k):
                        assert use(k,4) and rev[a,k]['extra_delta']
                        return pred[a,k]
                    return b[k]
                H=sorted(health[f1],key=lambda k:float(choose(k)['score']))
                cut=float(choose(H[114])['score'])
                cutmap[a,name,f]=cut
                if a!='base':
                    gates.append(dict(arm=a,rule=name,eval_fold=f,gate_fold=f2 if order else '',rank=order or '',gate=gate,
                       gate_keys='|'.join(map(key,health[f2])) if order else '',cal_fold=f1,cal_keys='|'.join(map(key,health[f1])),
                       cal_actions=sum(action(k) for k in H),cut=cut,cal_rank115=key(H[114]),eval_graphs='|'.join(str(g) for g in G if fold((g,0))==f)))
                for k in H:
                    sources.append(dict(arm=a,rule=name,eval_fold=f,cal_fold=f1,g=k[0],row=k[1],read_add=int(action(k)),score=choose(k)['score'],above=int(float(choose(k)['score'])>cut)))
                for k in keys:
                    if fold(k)!=f:continue
                    z=choose(k);act=int(action(k));request=rev[a,k] if act else {}
                    repeat=a.endswith('_repeat')
                    shared=int(request.get('shared',0))
                    p=int(z['p']);m=int(z['candidates'])
                    assert p==int(split[k[0]]['p']) and m==int(split[k[0]]['members'])
                    d=dict(arm=a,rule=name,g=k[0],row=k[1],fold=f,scope=truth[k]['scope'],scale=truth[k]['scale'],member=truth[k]['member'],
                        original_trigger=int(use(k,4)),trigger=int(use(k,gate)),read_add=act,dropped=int(a!='base' and use(k,4) and not act),
                        node=request.get('node',''),shared=shared,score=float(z['score']),cut=cut,top=z['top'],first=z['first'],**evaluate(z,truth[k],cut),
                        new_site=act*int(not repeat),used_health_add=act-shared,initial_reads=2*p,acquire_add=act,load_add=0,switch_add=0,
                        online_health_add=0,fits=(1+act)*m,ms=float(z['ms']),prob_ms=float(z['prob_ms']))
                    assert abs(d['ms']-sum(float(z[col]) for col in ['initial_ms','choice_ms','refit_ms']))<1e-10
                    u[a,name][k]=d;allkeys.append(d)
                    if a!='base':counts[a,name]+=act
    assert len(gates)==81 and len(allkeys)==33600 and len(sources)==10080
    assert all(len({counts[a,name] for a in arms})==1 for name in ('original','q85','q90'))
    # Read reference outputs only after every threshold and decision has been reconstructed.
    for old in read(A+'thresholds.csv'):assert cutmap[old['arm'],'original',int(old['fold'])]==float(old['cut'])
    cuts=index(read(V+'cuts.csv'),lambda r:(r['arm'],r['rule'],int(r['eval_fold'])))
    for k in gates:
        r=cuts[k['arm'],k['rule'],k['eval_fold']]
        for v in ['cal_fold','gate_fold','rank']:assert str(k[v])==r[v]
        for v in ['cal_keys','gate_keys']:assert set(k[v].split('|'))==set(r[v].split('|'))
        for v in ['gate','cut']:assert k[v]==float(r[v])
    for path,n in [(A+'cases.csv',12000),(V+'keys.csv',32400)]:
        old=read(path);assert len(old)==n
        for r in old:
            d=u[r['arm'],r.get('rule','original')][dim(r)]
            for f in set(d)&set(r)-{'trigger','dropped'}:
                if f in ['ms','prob_ms','cut','score']:assert d[f]==float(r[f]),(path,f)
                else:assert str(d[f])==r[f],(path,f,dim(r),d[f],r[f])
    analyze(u,byscope)
    save('cuts',gates);save('calibration',sources);save('keys',allkeys);save('failures',[],['arm','rule','g','row','error'])
    return {'original_predictions':12000,'original_actions':8739,'cuts':len(gates),'v11_keys':32400,'cal_rows':len(sources),
       'added_each':{name:counts[arms[0],name] for name in ('original','q85','q90')}}
def analyze(u,byscope):
    weights=np.array([np.bincount(z,minlength=30) for z in np.random.default_rng(11).integers(0,30,size=(2000,30))])
    cols='alarm top_hit hit wrong read_add raw_top refusal trigger issued failed above tol_ok recovered extra top_n fits new_site used_health_add acquire_add switch_add load_add online_health_add initial_reads ms prob_ms'.split()
    summaries=[];paired=[];changes=[]
    for scope,kk in byscope.items():
        X={k:np.asarray([[d[i][c] for c in cols] for i in kk]) for k,d in u.items()}
        for (a,name),x in X.items():
            take=x[:,7]==1
            old=X[a,'original'][:,7]==1
            assert not (take&~old).any()
            masks={'all':np.ones(len(x),bool),'trigger':take,'silent':~take}
            if name!='original':masks['dropped']=old&~take
            refs=[]
            if a!='base':refs.append(('base','original'))
            if name!='original':refs.append((a,'original'))
            if a.endswith('_active'):refs.extend([(a.replace('_active',v),name) for v in ['_random','_repeat']])
            for cohort,mask in masks.items():
                dmask=mask.reshape(30,-1)
                n=int(mask.sum())
                masses=weights@dmask.sum(1);ok=masses>0
                common=dict(arm=a,rule=name,scope=scope,cohort=cohort,n=n,graphs=int(dmask.any(1).sum()),draws=int(ok.sum()))
                assert n>0
                def limits(v):
                    vm=(v*mask[:,None]).reshape(30,-1,v.shape[1]).sum(1)
                    return np.quantile(weights[ok]@vm/masses[ok,None],[.025,.975],axis=0)
                lo,hi=limits(x[:,:8])
                sums=x[mask].sum(0)
                r=dict(**common,**{k:int(sums[j]) for j,k in enumerate(cols[:-2])},
                     fp=int(sums[0]) if scope=='healthy' else '',top_after_alarm=sums[1]/sums[0] if scope!='healthy' and sums[0] else '',
                     reads_per100=100*sums[4]/n,ms_median=np.median(x[mask,-2]),ms_p95=np.quantile(x[mask,-2],.95),
                     prob_median=np.median(x[mask,-1]),prob_p95=np.quantile(x[mask,-1],.95))
                for j,k in enumerate(cols[:8]):r.update({k+'_rate':sums[j]/n,k+'_lo':lo[j],k+'_hi':hi[j]})
                summaries.append(r)
                for ref,rr in refs:
                    y=X[ref,rr];delta=x[:,:6]-y[:,:6];low,high=limits(delta)
                    out=dict(**common,reference=ref,reference_rule=rr)
                    for j,k in enumerate(cols[:6]):
                        z=delta[mask,j]
                        out.update({k+'_gain':int((z>0).sum()),k+'_loss':int((z<0).sum()),k+'_pp':100*z.mean(),
                                    k+'_lo':100*low[j],k+'_hi':100*high[j]})
                    paired.append(out)
                    if cohort=='all':
                        for idx in np.flatnonzero((delta[:,:4]!=0).any(1)):
                            g,row=kk[idx];changes.append(dict(arm=a,rule=name,reference=ref,reference_rule=rr,g=g,row=row,scope=scope,
                               triggered=int(take[idx]),original_trigger=int(old[idx]),**{c:int(delta[idx,j]) for j,c in enumerate(cols[:6])}))
    s={(r['arm'],r['rule'],r['scope'],r['cohort']):r for r in summaries}
    for v in read(A+'summary.csv'):
        r=s[v['arm'],'original',v['scope'],v['cohort']]
        for f in set(r)&set(v)-{'rule','fp','top_after_alarm'}:
            if f in ['arm','scope','cohort']:continue
            assert abs(r[f]-float(v[f]))<1e-9,(f,v[f],r[f])
    for v in read(V+'summary.csv'):
        a,name,scope=v['arm'],v['rule'],v['scope']
        for key in ['fp','alarm','top']:
            r=s[a,name,'healthy' if key=='fp' else scope,'all']
            col={'fp':'alarm','alarm':'alarm','top':'top_hit'}[key]
            assert int(v['top_hit' if key=='top' else key])==r[col]
            for suff in ['_rate','_lo','_hi']:assert abs(float(v[key+suff])-r[col+suff])<1e-10
    pairs={(r['arm'],r['rule'],r['scope'],r['cohort'],r['reference'],r['reference_rule']):r for r in paired}
    nchecked=0
    for v in read(V+'pairs.csv'):
        for key in ['fp','alarm','top']:
            p=pairs[v['arm'],v['rule'],'healthy' if key=='fp' else v['scope'],'all',v['reference'],'original' if v['reference']=='base' else v['reference_rule']]
            col={'fp':'alarm','alarm':'alarm','top':'top_hit'}[key]
            for suffix,right in [('gain','gain'),('loss','loss'),('pp','pp'),('pp_lo','lo'),('pp_hi','hi')]:
                assert abs(float(v[key+'_'+suffix])-p[col+'_'+right])<1e-9
            nchecked+=1
    m=0
    for v in read(A+'paired.csv'):
        idx=(v['a'],'original',v['scope'],v['cohort'],v['b'],'original')
        if idx not in pairs or v['metric'] not in cols[:6]:continue
        p=pairs[idx];k=v['metric']
        factor=100 if k=='read_add' else 1
        for left,right in [('delta','pp'),('lo','lo'),('hi','hi')]:assert abs(float(v[left])*factor-p[k+'_'+right])<1e-9
        m+=1
    meta['pair_checks']=dict(v11=nchecked,original=m)
    save('summary',summaries);save('paired',paired);save('changes',changes)
sys.addaudithook(guard)
try:
    meta['verified']=main()
    meta['after']=threadpoolctl.threadpool_info()
    assert all(i['num_threads']==1 for i in meta['before']+meta['after'])
    meta['ok']=True; print(meta['verified'],meta['pair_checks'])
except BaseException:meta['error']=traceback.format_exc();raise
finally:
    copy=list(log)
    with rpath.with_suffix('.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['time','path','write','approved']);w.writerows(copy)
    meta.update(end=now(),seconds=time.perf_counter()-t,peak=psutil.Process().memory_info().peak_wset,events=len(copy),
        blocked=sum(1-r[-1] for r in copy),events_sha=sha(rpath.with_suffix('.csv').read_bytes()))
    with rpath.with_suffix('.json').open('x',encoding='utf8') as f:json.dump(meta,f,indent=2,ensure_ascii=False)
    print(rpath.name,meta['seconds'])
