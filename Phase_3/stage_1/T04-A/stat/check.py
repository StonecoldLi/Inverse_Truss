"""Arithmetic checks of the frozen aggregate and equal-observation comparisons.
Only scoring arithmetic. No prediction, threshold adjustment, or training.
"""
import csv, os, sys, datetime, hashlib, time, json, traceback, math
from pathlib import Path
from collections import Counter,defaultdict
import xml.etree.ElementTree as ET
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
import psutil
from threadpoolctl import threadpool_info
D=Path(__file__).resolve().parent
CASE=D.parent/'cases.csv'
SPLIT=D.parent/'split.csv'
run=datetime.datetime.now().astimezone().strftime('%Y%m%dT%H%M%S_%f')
log=[]
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    wr=bool(args[2] & (os.O_CREAT|os.O_TRUNC|os.O_APPEND|os.O_RDWR|os.O_WRONLY))
    if not wr and D.parents[3] not in p.parents:return
    ok=p.parent==D or (not wr and p in (CASE,SPLIT))
    log.append([str(p.relative_to(D.parent)) if D.parent in p.parents else str(p),int(wr),int(ok)])
    if not ok:raise PermissionError(str(p))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def write(name,q):
    import io
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(q[0]))
    w.writeheader();w.writerows(q)
    b=f.getvalue().encode('utf-8-sig')
    p=D/name
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as t:t.write(b)
    return sha(p)
def equal(r,k,x):
    if x is None:assert r[k]=='',(k,r[k])
    else:assert abs(float(r[k])-x)<1e-9,(k,r[k],x)
def checked():
    split={r['g']:r for r in rows(SPLIT)}
    # Recompute post-submission decisions without importing the aggregation module.
    q=defaultdict(list);health=defaultdict(list);cuts=defaultdict(set)
    selected={};n=0
    expected=Counter()
    for r in rows(CASE):
        n+=1
        g=r['g'];j=(g,int(r['row']));cond=r['condition'];m=r['method']
        f=int(split[g]['fold'])
        key=(cond,m,r['scope'])
        cuts[cond,m,f].add(float(r['cut']))
        if r['scope']=='healthy':
            health[cond,m,(f-1)%3].append((float(r['score']),j))
        above=float(r['score'])>float(r['cut'])
        alarm=above and r['tol_ok']=='1' and r['failed']=='0'
        truth={v for v in [r['member'],r['member2']] if v}
        listed=r['top'].split('|') if r['top'] else []
        assert len(listed)==len(set(listed))<=3
        raw=bool(truth and set(listed)>=truth)
        show=listed if alarm and r['refusal']=='0' else []
        top=bool(show and raw)
        first=bool(show and int(r['group_n'])==1 and truth=={r['first']})
        for k,val in zip(['above','alarm','raw_top','top_hit','hit'],[above,alarm,raw,top,first]):
            assert val==bool(int(r[k])),(j,key,k)
        assert int(r['recovered'])==len(truth & set(show))
        assert int(r['extra'])==len(set(show)-truth)
        if r['scope']=='pair':assert len(truth)==2
        q[key].append((j,int(alarm),int(top),int(first),r['role'],r['d']))
        if cond in ['geo10','fix01','prop05','geo100','rand100']:
            selected[cond,m,j]=(float(r['score']),r['top'],r['first'],float(r['cut']),int(alarm),int(top),r['scope'],int(r['floor']))
        expected[key]+=1
    assert set(cuts)==set(health)
    for k,v in cuts.items():
        h=health[k]
        assert len(h)==len(set(j for _,j in h))==120
        assert v=={sorted(h)[114][0]},(k,v)
    res={(r['condition'],r['method'],r['scope']):r for r in rows(D/'results.csv')}
    boot=np.random.default_rng(11).integers(0,30,size=(2000,30))
    metrics={};calc=0
    for k,items in q.items():
        if k[2]=='healthy':continue
        r=res[k]
        cells=defaultdict(list);hmother=Counter()
        for (g,j),alarm,top,hit,role,d in items:cells[g,role if k[2]!='pair' else 'all',d if k[2]!='pair' else 'all'].append(top)
        gvalues=defaultdict(list)
        for (g,role,d),v in cells.items():gvalues[g].append(sum(v)/len(v))
        v=np.array([sum(a)/len(a) for _,a in sorted(gvalues.items())])
        assert len(v)==30
        healthy=q[k[0],k[1],'healthy']
        for (g,j),a,*_ in healthy:hmother[g]+=a
        u=np.array([hmother[g]/12 for g in sorted(split)])
        equal(r,'n',len(items));equal(r,'health_n',len(healthy))
        equal(r,'false_alarm',sum(hmother.values()));equal(r,'top_hit',sum(a[2] for a in items))
        equal(r,'hit',sum(a[3] for a in items));equal(r,'alarm',sum(a[1] for a in items))
        for field,b in [('top_hit_rate',v),('false_rate',u)]:
            lo,hi=np.quantile(b[boot].mean(axis=1),[.025,.975])
            equal(r,field,float(b.mean()));equal(r,field+'_lo',lo);equal(r,field+'_hi',hi)
        metrics[k]=(v,u);calc+=1
    paired=0
    for r in rows(D/'paired.csv'):
        if r['scope'] not in ('primary','strong','pair'):continue
        a=(r['left'],r['method'],r['scope']);b=(r['right'],r['reference_method'],r['scope'])
        for idx,name in [(0,'top_hit_pp'),(1,'fp_pp')]:
            val=100*(metrics[a][idx]-metrics[b][idx])
            lo,hi=np.quantile(val[boot].mean(axis=1),[.025,.975])
            equal(r,name,val.mean());equal(r,name+'_lo',lo);equal(r,name+'_hi',hi)
        l={t[0]:t[2] for t in q[a]};rt={t[0]:t[2] for t in q[b]}
        assert l.keys()==rt.keys()
        equal(r,'gain',sum(x>rt[j] for j,x in l.items()))
        equal(r,'loss',sum(x<rt[j] for j,x in l.items()))
        paired+=1
    # Separate changes of calibrated decisions from changes of continuous scores or lists.
    switches=[];summaries=[]
    for left,right,floor in [('geo10','fix01',2),('geo10','prop05',0),('geo100','rand100',None)]:
        for m in ['A0','P10','Simple']:
            for scope in ['healthy','primary','strong','pair']:
                ref=q[left,m,scope]
                grp=Counter();diff=[];graphs=set()
                for j,*_ in ref:
                    a=selected[left,m,j];b=selected[right,m,j]
                    if floor is not None and a[7]!=floor:continue
                    graphs.add(j[0])
                    grp['n']+=1
                    diff.append(abs(a[0]-b[0]))
                    grp['unmatched_score']+=not math.isclose(a[0],b[0],rel_tol=1e-9,abs_tol=1e-9)
                    grp['unmatched_top']+=a[1]!=b[1]
                    grp['unmatched_first']+=a[2]!=b[2]
                    grp['cut_diff']+=a[3]!=b[3]
                    grp['changed_alarm']+=a[4]!=b[4]
                    grp['changed_top_hit']+=a[5]!=b[5]
                    if a[4:6]!=b[4:6] or a[1:3]!=b[1:3]:
                        switches.append(dict(original=left,comparison=right,method=m,g=j[0],row=j[1],scope=scope,
                           score_a=a[0],score_b=b[0],list_a=a[1],list_b=b[1],first_a=a[2],first_b=b[2],
                           cut_a=a[3],cut_b=b[3],alarm_a=a[4],alarm_b=b[4],hit_a=a[5],hit_b=b[5]))
                summaries.append(dict(original=left,comparison=right,method=m,scope=scope,graphs=len(graphs),max_diff=max(diff),**grp))
    for name in ['curves.svg','budget.svg','reliability.svg']:
        p=D/name
        if p.exists():
            svg=p.read_text(encoding='utf-8')
            ET.fromstring(svg);assert all(v not in svg.lower() for v in ['nan','infinity','undefined'])
    out={'equal_scores.csv':write('equal_scores.csv',summaries)}
    if switches:out['switch_keys.csv']=write('switch_keys.csv',switches)
    return dict(events=n,health_groups=len(health),aggregate_rows=calc,paired_rows=paired,
        max_score_diff=max(z['max_diff'] for z in summaries),
        score_diffs=sum(z['unmatched_score'] for z in summaries),
        list_diffs=sum(z['unmatched_top'] for z in summaries),
        switches=len(switches),outputs=out)
def main():
    if not __debug__:raise RuntimeError('Run with assertions')
    t0=time.perf_counter()
    sys.addaudithook(guard)
    info=dict(command=[sys.executable,'-I','-B',__file__],stamp=run,python=sys.version,numpy=np.__version__,
              cpu=os.environ.get('PROCESSOR_IDENTIFIER'),threads=threadpool_info(),ok=False)
    try:
        assert all(r['num_threads']==1 for r in info['threads'])
        paths=[Path(__file__).resolve(),CASE,SPLIT,D/'results.csv',D/'paired.csv',D/'curves.svg',D/'budget.svg',D/'reliability.svg']
        paths=[p for p in paths if p.exists()]
        info['inputs']={str(p.relative_to(D.parent)):sha(p) for p in paths}
        info['result']=checked()
        assert info['inputs']=={str(p.relative_to(D.parent)):sha(p) for p in paths}
        info['ok']=True
        print(info['result'])
    except BaseException:
        info['error']=traceback.format_exc()
        raise
    finally:
        mem=psutil.Process().memory_info()
        info.update(seconds=time.perf_counter()-t0,peak_bytes=getattr(mem,'peak_wset',mem.rss),opens=log.copy())
        with (D/f'check_{run}.json').open('x',encoding='utf-8') as f:json.dump(info,f,ensure_ascii=False,indent=2)
        print(run,info['ok'])
if __name__=='__main__':main()
