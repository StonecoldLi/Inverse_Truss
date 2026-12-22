"""Reliability of frozen development predictions. No fitting, threshold search, or row exclusion by outcome."""
from pathlib import Path
import time,os,sys,datetime as dt,platform,csv,io,json,hashlib,traceback,math,collections
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import psutil,threadpoolctl,scipy
from scipy.special import expit
from functools import lru_cache

if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode):
    raise RuntimeError('run with -I -B, never -O')
D=Path(__file__).resolve().parent
B=D.parent
ROOT=B.parents[2]
PINS={B/p for p in ['cases.csv','split.csv','freeze.json','score.json']}
PINS.update(D/p for p in ['analyze.py','figures.py','plan.md'])
stamp=dt.datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
log=D/'logs'
log.mkdir(exist_ok=True)
start=time.perf_counter()
def now():return dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
def threads():return [{'name':i['prefix'],'n':i['num_threads'],'version':i['version']} for i in threadpoolctl.threadpool_info()]
audit=dict(start=now(),ok=False,command=[sys.executable,'-I','-B','analyze.py'],python=sys.version,processor=platform.processor(),
           numpy=np.__version__,scipy=scipy.__version__,threads=threads(),outputs={})
access=[]
def guard(name,args):
    if name!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    w=bool(args[2] & (os.O_TRUNC|os.O_WRONLY|os.O_CREAT|os.O_RDWR|os.O_APPEND))
    if not w and ROOT not in p.parents:return
    ok=(not w and p in PINS) or (D in p.parents and (not w or bool(args[2]&os.O_EXCL)))
    access.append([now(),p.relative_to(ROOT).as_posix() if ROOT in p.parents else str(p),int(w),int(ok)])
    if not ok:raise PermissionError(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
    return h.hexdigest()
def obj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def source(p):
    with p.open(encoding='utf-8-sig',newline='') as fd:
        yield from csv.DictReader(fd)
def emit(name,value):
    p=D/name
    b=value.encode('utf-8') if isinstance(value,str) else value
    if p.exists():assert p.read_bytes()==b,('unexpected change',name)
    else:
        with p.open('xb') as f:f.write(b)
    audit['outputs'][name]=sha(p)
def table(name,data,keys=None):
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=keys or list(data[0]),lineterminator='\n')
    w.writeheader();w.writerows(data)
    emit(name+'.csv',f.getvalue().encode('utf-8-sig'))
SCOPES=('primary','strong','d10','d25','d50','d80')
EVENTS=('damage','in_joint','out_joint','in_given_damage','out_given_damage','damage_restricted')
METHODS=('raw','cal')
SPLITS={'d10':.10,'d25':.25,'d50':.50,'d80':.80}
@lru_cache(None)
def draws(n):
    return np.random.default_rng(11).integers(0,n,size=(2000,n))
def safe(a,b):return a/b if b else ''
def probabilities(row,z):
    # Conditional odds of damaged and listed versus healthy equal the full odds times q.
    a,b=map(float,(row[z+'_logit_d'],row[z+'_logit_in']))
    p,q=map(float,(row[z+'_d'],row[z+'_in']))
    assert 0<=p<=1 and 0<=q<=1 and not np.isnan([a,b,p,q]).any()
    assert abs(expit(a)-p)<1.e-10 and abs(expit(b)-q)<1.e-10
    pq=p*q;po=p*expit(-b)
    c=float(expit(a-np.logaddexp(0.,-b)))
    assert math.isfinite(c) and abs(pq+po-p)<1.e-10
    assert abs(c*(1-p+pq)-pq)<1.e-10
    if 'condition' in row:
        for field,value in [('joint_in',pq),('joint_out',po),('out_given_d',expit(-b)),('restricted',c)]:
            assert abs(float(row[z+'_'+field])-value)<1.e-10,(row['g'],row['row'],field)
    return (p,pq,po,q,expit(-b),c)
def split_and_rows():
    split=list(source(B/'split.csv'))
    meta={r['g']:r for r in split if r.get('role','dev')=='dev'}
    assert set(meta)==set(map(str,range(25,55))) and len(split)==len(meta)
    assert len(set(r['parent'] for r in meta.values()))==30
    assert collections.Counter(r['fold'] for r in meta.values())==dict.fromkeys(['0','1','2'],10)
    assert {g for g in meta if meta[g]['design']=='1'}=={'35','45'}
    assert collections.Counter(r['scale'] for r in meta.values())==dict.fromkeys(['S1','S2','S3','S4','S5'],6)
    rows=[];seen=set();freq=collections.Counter();cells=collections.Counter()
    for r in source(B/'cases.csv'):
        if r['condition']!='geo10':continue
        g,j=r['g'],int(r['row'])
        assert (g,j) not in seen and g in meta
        seen.add((g,j))
        assert all(meta[g][k]==r[k] for k in ('fold','scale','design'))
        s=r['scope'];freq[g,s]+=1
        assert not int(r.get('failed',0))
        assert int(r['probability_eligible'])==int(s!='pair')
        if s=='pair':continue
        assert s in ('primary','strong','healthy')
        d=0 if s=='healthy' else float(r['d'])
        inc=int(r['raw_top']);assert inc in (0,1)
        role=r.get('role','')
        if s!='healthy':
            assert d in ((.1,.25) if s=='primary' else (.50,.80))
            cells[g,role,d]+=1
            assert int(r['list_miss'])==1-inc and int(r['actual_screen_miss'])==0
            if 'member' in r and 'top' in r:assert inc==int(r['member'] in r['top'].split('|'))
        else:assert not inc
        rows.append((g,j,s,d,inc,probabilities(r,'raw'),probabilities(r,'cal')))
    assert len(seen)==1200 and len(rows)==1080
    assert all(freq[g,s]==(4 if s=='pair' else 12) for g in meta for s in ('healthy','primary','strong','pair'))
    if all(k[1] for k in cells):
        assert len(cells)==360 and set(cells.values())=={2}
    else:
        assert len(cells)==120 and set(cells.values())=={6}
    return meta,sorted(rows)
def pack(rows):
    g=np.array([r[0] for r in rows])
    h=np.array([r[2]=='healthy' for r in rows])
    i=np.array([bool(r[4]) for r in rows])
    out=(~h)&(~i);allrows=np.ones(len(rows),dtype=bool)
    data=np.array([[r[5],r[6]] for r in rows])
    assert data.shape==(len(rows),2,6) and np.isfinite(data).all()
    use=[allrows,allrows,allrows,~h,~h,h|i]
    target=[~h,i,out,i,out,i]
    return g,h,i,data,use,target
def stats(y,p,health,group_ids,n_graphs):
    assert len(y)==len(p)==len(group_ids)==len(health)
    n=len(y);assert n>0 and p.shape==(n,2)
    scores=(p-y[:,None])**2
    raw,cal=scores.mean(axis=0)
    dif=scores[:,1]-scores[:,0]
    top=np.bincount(group_ids,weights=dif,minlength=n_graphs)
    bot=np.bincount(group_ids,minlength=n_graphs)
    assert np.all(bot>0) and abs(cal-raw-top.sum()/bot.sum())<1e-12
    lo=hi='';b=0
    if n_graphs>=3:
        draw=draws(n_graphs)
        vec=top[draw].sum(1)/bot[draw].sum(1)
        b=len(vec);lo,hi=np.percentile(vec,[2.5,97.5])
    nh=int(health.sum());nd=n-nh
    ans=dict(graphs=n_graphs,n=n,healthy=nh,damage=nd,positive=int(y.sum()),rate=y.mean(),
             raw_mean=p[:,0].mean(),cal_mean=p[:,1].mean(),raw_brier=raw,cal_brier=cal,delta=cal-raw,
             delta_lo=lo,delta_hi=hi,draws=b)
    for col,method in enumerate(METHODS):
        ans[method+'_healthy_brier']=safe(scores[health,col].sum(),nh)
        ans[method+'_damage_brier']=safe(scores[~health,col].sum(),nd)
        assert abs(np.sum(scores[:,col])-scores[health,col].sum()-scores[~health,col].sum())<1e-10
    return ans
def calibr_bins(y,p):
    # The 0.1, ..., 0.9 boundaries are the actual float parses of k/10.
    edges=np.arange(11,dtype=float)/10.
    number=np.searchsorted(edges[1:-1],p,side='right')
    z=[]
    for j in range(10):
        m=number==j;cnt=int(m.sum())
        z.append(dict(bin=j,lower=j/10,upper=(j+1)/10,n=cnt,positive=int(y[m].sum()),pred=safe(p[m].sum(),cnt),
                      observed=safe(y[m].sum(),cnt),brier=safe(np.square(p[m]-y[m]).sum(),cnt)))
    assert sum(r['n'] for r in z)==len(y) and sum(r['positive'] for r in z)==int(y.sum())
    assert abs(sum(r['brier']*r['n'] for r in z if r['n'])-np.square(p-y).sum())<1e-10
    return z
def unit_checks():
    y=np.arange(11)%2
    assert [r['n'] for r in calibr_bins(y,np.arange(11)/10)]==[1]*9+[2]
    row=dict(raw_d='1',raw_in='0',raw_logit_d='1000',raw_logit_in='-1000')
    assert probabilities(row,'raw')[-1]==.5
    row.update(raw_d='.25',raw_in='.8',raw_logit_d=str(math.log(1/3)),raw_logit_in=str(math.log(4)))
    assert abs(probabilities(row,'raw')[-1]-.2/.95)<1e-14
    b=stats(np.array([0,1,1]),np.array([[.1,.9],[.1,.9],[.1,.9]]),np.array([1,0,0],bool),np.array([0,1,1]),2)
    assert b['draws']==0 and b['delta_lo']=='' and abs(b['delta']+.8/3)<1e-14
    return ['bin_edges','saturated_logits','restricted_odds','ratio_of_totals']
def main():
    audit['inputs']={p.relative_to(B).as_posix():sha(p) for p in sorted(PINS)}
    assert obj(B/'score.json')['cases_sha256']==sha(B/'cases.csv')=='7b8b62ba99e603228832f5691874f7adc26c693b849e2a62d0297751b04b5a9e'
    meta,rows=split_and_rows()
    audit['controls']=unit_checks()
    G,H,I,Q,U,Y=pack(rows)
    scope=np.array([r[2] for r in rows]);d=np.array([r[3] for r in rows])
    arms=[];strata=[];bygraph=[];bins=[];events=[];support=[]
    for k,event in enumerate(EVENTS):
        for j,(g,row,s,amp,*_) in enumerate(rows):
            included=bool(U[k][j])
            events.append(dict(event=event,g=g,row=row,scope=s,d=amp,included=int(included),
                 y=int(Y[k][j]) if included else '',raw=Q[j,0,k],cal=Q[j,1,k]))
    groups=[('all','all',sorted(meta))]
    for key in ('scale','design'):
        for level in sorted({m[key] for m in meta.values()}):
            groups.append((key,level,sorted(g for g in meta if meta[g][key]==level)))
    groups.extend(('g',g,[g]) for g in sorted(meta))
    for label in SCOPES:
        t=(scope==label) if label in ('primary','strong') else (d==SPLITS[label])
        assert t.sum()==(360 if label in ('primary','strong') else 180)
        for axis,level,glist in groups:
            mask=np.isin(G,glist)
            tested=mask&t
            common=mask&(H|t)
            hit=int(I[tested].sum());n=int(tested.sum());healthy=int(H[mask].sum())
            support.append(dict(scope=label,axis=axis,level=level,graphs=len(glist),healthy=healthy,n=n,in_top=hit,
                     outside_top=n-hit,outside_rate=(n-hit)/n,restricted_n=healthy+hit,full_n=healthy+n))
            results={}
            for k,event in enumerate(EVENTS):
                active=common&U[k]
                ids=np.searchsorted(glist,G[active])
                y=Y[k][active].astype(int)
                p=Q[active,:,k]
                assert len(y)==([healthy+n]*3+[n,n,healthy+hit])[k]
                assert int(y.sum())==[n,hit,n-hit,hit,n-hit,hit][k]
                summary=stats(y,p,H[active],ids,len(glist))
                results[event]=summary
                rec=dict(scope=label,event=event,axis=axis,level=level,**summary)
                if axis=='g':bygraph.append(rec)
                elif axis!='all':strata.append(rec)
                else:
                    arms.append(rec)
                    for ix,method in enumerate(METHODS):
                        bins.extend(dict(scope=label,event=event,series=method,**r) for r in calibr_bins(y,p[:,ix]))
            for name in ['raw_brier','cal_brier','delta']:
                assert abs(results['in_given_damage'][name]-results['out_given_damage'][name])<1e-10
    assert [len(s) for s in [arms,strata,bygraph,bins,events,support]]==[36,252,1080,720,6480,228]
    table('brier',arms);table('strata',strata);table('by_graph',bygraph)
    table('bins',bins);table('events',events);table('population',support)
    table('failures',[],['g','row','event','reason'])
    env={}
    exec(compile((D/'figures.py').read_bytes(),'figures.py','exec'),env)
    env['render'](arms,bins,SCOPES,EVENTS,emit)
    assert audit['inputs']=={p.relative_to(B).as_posix():sha(p) for p in sorted(PINS)}
    return dict(graphs=30,scored=1080,pair_excluded=120,summary_rows=len(arms),strata_rows=len(strata),graph_rows=len(bygraph),
                bin_rows=len(bins),events=len(events),draws=2000,seed=11)
if __name__=='__main__':
    sys.addaudithook(guard)
    try:
        audit['summary']=main()
        audit['threads_end']=threads()
        assert all(t['n']==1 for t in audit['threads']+audit['threads_end'])
        audit['ok']=True
        print(audit['summary'])
    except BaseException:
        audit['error']=traceback.format_exc()
        raise
    finally:
        snap=access.copy()
        p=log/(stamp+'.csv')
        with p.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['at','path','write','allowed']);w.writerows(snap)
        audit.update(ended=now(),seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset,events=len(snap),
                     blocked=sum(1-e[3] for e in snap),access_sha=sha(p))
        with (log/(stamp+'.json')).open('x',encoding='utf8') as f:json.dump(audit,f,indent=2,ensure_ascii=False)
        print(stamp)
