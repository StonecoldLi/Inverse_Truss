"""Read-only, execution-side check of K4b probability semantics on frozen T04-B records."""
import os, sys, csv, io, json, math, hashlib, datetime, time, traceback
from pathlib import Path
from collections import Counter,defaultdict
start=time.perf_counter()
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[env]='1'
import numpy as np, psutil, threadpoolctl
import scipy
from scipy.special import expit
R=Path(__file__).resolve().parent
B=R.parents[1]
V=B/'revision'
assert R.name=='probability' and R.parent.name=='K4b' and B.name=='T04-B'
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
folders={B:'ff32ab5105fcecef46ac28d8ab1aa9e7d27865bb1658693d9a3556147b99cc8c',
         V:'e86252e04d062c980ca22e9c253ddd1683c7c017358a6dd480054e371fcd9c21'}
base=['cases.csv','oof.csv','split.csv','reliability/brier.csv','freeze.json']
revision=['brier_sensitivity.csv','predictions.csv','gate_margins.csv']
for i in range(3):
    base.extend([f'fold{i}.json',f'health{i}.csv'])
    base.extend(f'routing/f{i}/{k}.csv' for k in ('fit','health','evaluate'))
    revision.append(f'fit{i}.json')
allowed={R/'check.py',R/'plan.md',B/'manifest.csv',V/'manifest.csv'}
for d,files in ((B,base),(V,revision)):
    allowed.update(d/x for x in files)
logdir=R/'logs'
logdir.mkdir(exist_ok=True)
stamp=datetime.datetime.now().astimezone()
log=logdir/(stamp.strftime('%Y%m%d_%H%M%S_%f')+'.json')
targets={log}
events=[]
def pathstr(p):
    return p.relative_to(B).as_posix() if B in p.parents else str(p)
def guard(ev,args):
    if ev!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    path=Path(os.path.abspath(os.fsdecode(args[0])))
    if B.parents[2] not in path.parents:return
    w=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=path in targets if w else path in targets|allowed
    events.append(dict(file=pathstr(path),mode='w' if w else 'r',ok=ok))
    if not ok:raise PermissionError(str(path))
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(p):return json.loads(p.read_bytes())
def read(p):
    with p.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def emit(name,b):
    p=R/name
    assert p.parent==R
    targets.add(p)
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as h:h.write(b)
def table(p,s):
    h=io.StringIO(newline='')
    w=csv.DictWriter(h,fieldnames=list(s[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(s)
    emit(p,h.getvalue().encode())
def askey(r):
    return (r.get('condition','geo10'),r['g'],r['row'])
def indexed(rows):
    d={askey(r):r for r in rows}
    assert len(d)==len(rows)
    return d
def keystr(k):return '/'.join(k)
def sig(x):
    assert math.isfinite(x)
    if x>=0:return 1/(1+math.exp(-x))
    z=math.exp(x)
    return z/(1+z)
def compare(k,v,err):
    e=abs(v-err)
    worst[k]=max(worst.get(k,0.),e)
    assert e<2e-12,(k,v,err)
def gate():
    roles=[]
    witness=[]
    precision=[]
    bycond=read(V/'gate_margins.csv')
    models=data(B/'freeze.json')['models']
    for f in range(3):
        m=models[f]
        assert m==data(B/f'fold{f}.json') and m['fold']==f and m['q_rank']==6
        alt=data(V/f'fit{f}.json')
        a,b=m['q']['a'],m['q']['b']
        assert a>0
        fit=indexed(read(B/f'routing/f{f}/fit.csv'))
        health=indexed(read(B/f'routing/f{f}/health.csv'))
        evaluation=indexed(read(B/f'routing/f{f}/evaluate.csv'))
        h_obs=indexed(read(B/f'health{f}.csv'))
        assert set(health)==set(h_obs)
        assert [len(o) for o in (fit,health,evaluation)]==[240,720,2400]
        assert set(fit)=={k for k,t in cases.items() if k[0]=='geo10' and int(t['fold'])==(f+2)%3 and t['scope'] in ('healthy','primary')}
        assert set(health)=={k for k,t in cases.items() if int(t['fold'])==(f+1)%3 and t['scope']=='healthy'}
        assert set(evaluation)=={k for k,t in cases.items() if int(t['fold'])==f}
        q_fit={k:x for k,x in fit.items() if x['target']=='1'}
        assert len(q_fit)==120 and sum(int(r['in_list']) for r in q_fit.values())==m['q']['events']==alt['q_events']
        assert all(cases[k]['scope']=='primary' and cases[k]['raw_top']==r['in_list'] for k,r in q_fit.items())
        # Use the same sorted signed logit as a probability-independent comparison.
        rank=sorted(q_fit,key=lambda k:float(q_fit[k]['logit_in']))
        t=float(q_fit[rank[5]]['logit_in'])
        rawT=sig(t)
        calT=sig(a*t+b)
        compare('raw_cut',rawT,alt['raw_cut'])
        compare('cal_cut',calT,m['q_cut'])
        compare('cal_cut',calT,alt['cal_cut'])
        # Freeze.md displays eight places; full precision remains authoritative.
        shown=float(f'{calT:.8f}')
        assert sum(float(x['logit_in'])<t for x in q_fit.values())==5
        for name,rows,obs in [('fit_q',q_fit,None),('fit_H_excluded',{k:v for k,v in fit.items() if v['target']=='0'},None),
                              ('health',health,h_obs),('evaluation',evaluation,oof)]:
            count=Counter()
            ordered=[]
            for k,r in rows.items():
                x=float(r['logit_in'])
                assert r['logit_in']==oof[k]['logit_in']==cases[k]['logit_in']
                y=a*x+b
                p,z=sig(x),sig(y)
                native_raw,native_cal=float(expit(x)),float(expit(y))
                assert (native_raw<alt['raw_cut'])==(native_cal<m['q_cut'])==(x<t)
                alt_cross=(z<m['q_cut'])!=(x<t)
                if alt_cross:assert x==t
                count['alt_cross']+=alt_cross
                if name=='fit_q' and x==t:
                    assert native_raw==alt['raw_cut'] and native_cal==m['q_cut']
                    precision.append(dict(fold=f,key=keystr(k),logit_limit=t,cal_logit_limit=y,
                        raw_native=native_raw,raw_alternate=p,cal_native=native_cal,cal_alternate=z,stored_cut=m['q_cut'],
                        native_vs_stored=int(native_cal<m['q_cut']),alternate_vs_own=int(z<calT),
                        alternate_vs_stored=int(alt_cross),native_vs_rounded=int(native_cal<shown),
                        absolute_error=abs(z-native_cal),ulps=(native_cal-z)/math.ulp(native_cal)))
                if obs is not None:
                    o=obs[k]
                    assert int(o['fold'])==f and float(o['q_cut'])==m['q_cut']
                    compare('raw_in',float(o['raw_in']),p)
                    compare('cal_in',float(o['cal_in']),z)
                    compare('cal_logit',float(o['cal_logit_in']),y)
                    p,z=float(o['raw_in']),float(o['cal_in'])
                    assert p==native_raw and z==native_cal
                low=x<t
                assert low==(p<rawT)==(z<calT)==(y<a*t+b)
                if obs is not None:
                    assert low==(z<m['q_cut'])==(p<alt['raw_cut'])
                low_shown=z<shown
                count['below']+=low
                count['equal']+=x==t
                count['near_rounded']+=low_shown!=low
                ordered.append((x,y,p,z,k))
                if obs is not None:
                    for pref,c in (('','geo10'),('matched_',k[0])):
                        alert=bool(float(r['score'])>m['cuts'][c] and int(r['tol_ok']) and not int(r['failed']))
                        refused=(int(r['group_n'])==0 or alert and (not r['top'] or int(r['group_n'])>3 or low)) and not int(r['failed'])
                        assert int(o[pref+'alarm'])==alert and int(o[pref+'refusal'])==refused
                        assert int(o[pref+'low'])==(alert and low)
                        assert int(o[pref+'issued'])==int(alert and not refused and int(r['group_n'])==1 and bool(r['first']))
                        count[pref+'alarm']+=alert
                        count[pref+'refusal']+=refused
                        count[pref+'would_change']+=alert and low!=low_shown
                if name=='fit_q' and k in rank[4:7]:
                    witness.append(dict(fold=f,rank=rank.index(k)+1,key=keystr(k),logit=x,cal_logit=y,raw=p,cal=z,
                        actual_q_cut=m['q_cut'],round8=shown,below_cut=int(low),below_round8=int(low_shown)))
            ordered.sort()
            for v,w in zip(ordered,ordered[1:]):
                assert v[0]<=w[0] and v[1]<=w[1] and v[2]<=w[2] and v[3]<=w[3]
            if name=='evaluation':
                for pref,policy in (('','frozen'),('matched_','matched')):
                    line,=[r for r in bycond if r['condition']=='ALL' and r['policy']==policy and int(r['fold'])==f]
                    assert int(line['below'])==count['below'] and int(line['alerts'])==count[pref+'alarm']
                    assert int(line['refusals'])==count[pref+'refusal']
            roles.append(dict(fold=f,role=name,n=len(rows),raw_cut=rawT,cal_cut=m['q_cut'],below=count['below'],equal=count['equal'],
                rule_disagreement=0,raw_eq_one=sum(v[2]==1 for v in ordered),cal_eq_one=sum(v[3]==1 for v in ordered),
                rounded_changes=count['near_rounded'],
                **{k:count[k] if obs is not None else '' for k in ['alarm','matched_alarm','refusal','matched_refusal','would_change','matched_would_change']}))
            if name!='fit_q':assert count['alt_cross']==0
    table('roles.csv',roles)
    assert len(precision)==3
    table('precision.csv',precision)
    table('boundaries.csv',sorted(witness,key=lambda r:(r['fold'],r['rank'])))
    return {name:{k:sum(int(r[k] or 0) for r in roles if r['role']==name) for k in ('n','below','equal','rounded_changes','alarm','matched_alarm','refusal','matched_refusal')} for name in ('fit_q','fit_H_excluded','health','evaluation')}

def brier():
    pred=indexed(read(V/'predictions.csv'))
    assert len(pred)==1200 and set(pred)=={k for k in cases if k[0]=='geo10'}
    graph_ids=sorted(graphs,key=int)
    assert len(graph_ids)==30
    band=defaultdict(set)
    loss={}
    floor=[data(V/f'fit{i}.json') for i in range(3)]
    models=data(B/'freeze.json')['models']
    for k,r in pred.items():
        t=cases[k]
        f=int(t['fold'])
        assert r['fold']==t['fold'] and k[1] not in floor[f]['graphs']
        x=float(t['logit_d'])
        assert floor[f]['a']==1.
        vals={'raw50':sig(x),'cal50':sig(models[f]['p']['a']*x+models[f]['p']['b']),'floor50':sig(x+floor[f]['b'])}
        for name,p in list(vals.items()):
            vals[name[:-2]+'33']=p/(2.-p)
        for name,p in vals.items():
            compare('prior_probability',p,float(r[name]))
        if t['scope']=='pair':
            assert t['probability_eligible']=='0'
            continue
        assert t['probability_eligible']=='1'
        band[t['scope']].add(k)
        damage=t['scope']!='healthy'
        if damage:band['d'+str(round(float(t['d'])*100))].add(k)
        loss[k]={name:(p-int(damage))**2 for name,p in vals.items()}
    assert len(loss)==1080 and len(band['healthy'])==360 and len(band['primary'])==len(band['strong'])==360
    assert band['d10']|band['d25']==band['primary'] and band['d50']|band['d80']==band['strong']
    assert all(len(band[k])==180 for k in ('d10','d25','d50','d80'))
    heads=sorted(band)
    tiers=[k for k in heads if k!='healthy']
    # Collapse raw squared errors to graph-level class totals, then reweight by integer case multiplicities.
    sums={};cnt={}
    for k in heads:
        cnt[k]=np.array([sum(g==j[1] for j in band[k]) for g in graph_ids])
        assert np.all(cnt[k]==(12 if k in ('healthy','strong','primary') else 6))
        for m in vals:
            sums[k,m]=np.array([math.fsum(loss[j][m] for j in sorted(band[k]) if g==j[1]) for g in graph_ids])
    original={r['scope']:r for r in read(B/'reliability/brier.csv') if r['event']=='damage'}
    rev=read(V/'brier_sensitivity.csv')
    cuts={}
    rng=np.random.default_rng(11)
    counts=np.array([np.bincount(ids,minlength=30) for ids in rng.integers(30,size=(2000,30))])
    for r in rev:
        s,i,j,k=r['scope'],r['test'],r['reference'],r['mix']
        assert (s,i,j,k) not in cuts and s in tiers
        d=cnt[s].sum()
        assert int(r['D'])==d and int(r['H'])==360 and int(r['draws'])==2000
        assert k in ('50_50','67_33')
        w=1 if k=='50_50' else 2
        assert int(r['original_counts'])==(w*d==360)
        compare('weight',float(r['damage_weight']),1/(1+w))
        # Integer factors on each observed squared error normalize the two classes separately.
        mulH=w
        mulD=360//d
        n=mulH*cnt['healthy']+mulD*cnt[s]
        he=sums['healthy',i]-sums['healthy',j]
        de=sums[s,i]-sums[s,j]
        dx=mulH*he+mulD*de
        for m,name in ((i,'test_brier'),(j,'ref_brier')):
            compare('score',float(r[name]),(mulH*sum(sums['healthy',m])+mulD*sum(sums[s,m]))/sum(n))
        compare('class_H',sum(he)/360,float(r['dH']))
        compare('class_D',sum(de)/d,float(r['dD']))
        delta=sum(dx)/sum(n)
        compare('delta',delta,float(r['delta']))
        interval=np.quantile((counts@dx)/(counts@n),[.025,.975])
        for name,v in zip(('lo','hi'),interval):compare('paired_CI',v,float(r[name]))
        cuts[s,i,j,k]=delta
        if int(r['original_counts']) and (i,j)==('cal50','raw50'):
            xs=sorted(band[s]|band['healthy'])
            assert len(xs)==int(original[s]['n'])==d+360
            direct=math.fsum(loss[z][i]-loss[z][j] for z in xs)/len(xs)
            compare('direct',direct,delta)
            compare('original',direct,float(original[s]['delta']))
    assert len(cuts)==108
    out=[]
    for s in ('primary','strong','d10','d25','d50','d80'):
        k='50_50' if len(band[s])==360 else '67_33'
        def delta(x='cal50',y='raw50',weight=k):return cuts[s,x,y,weight]
        out.append(dict(scope=s,health=360,damage=len(band[s]),damage_weight=len(band[s])/(360+len(band[s])),
            base=delta(),equal_weights=delta(weight='50_50'),weights_only_effect=delta(weight='50_50')-delta(),
            prior_1_3=delta('cal33','raw33'),prior_only_effect=delta('cal33','raw33')-delta(),
            floor_prior_1_3=delta('floor33','raw33')))
    table('weights.csv',out)
    return dict(eligible=len(loss),rows=len(rev),graphs=30,draws=2000,seed=11)
if __name__=='__main__':
    report={}
    tx=None
    hashes={}
    worst={}
    try:
        threads=threadpoolctl.threadpool_info()
        assert all(x['num_threads']==1 for x in threads)
        for d,files in ((B,base),(V,revision)):
            p=d/'manifest.csv'
            assert sha(p)==folders[d]
            manifest={r['path']:r['sha256'] for r in read(p)}
            for file in files:
                assert sha(d/file)==manifest[file]
        hashes={pathstr(p):sha(p) for p in sorted(allowed)}
        cases=indexed(read(B/'cases.csv'))
        oof=indexed(read(B/'oof.csv'))
        graphs={r['g']:r for r in read(B/'split.csv')}
        assert len(cases)==7200 and set(cases)==set(oof)
        assert all(oof[k].items()<=t.items() and t['fold']==graphs[k[1]]['fold'] for k,t in cases.items())
        report['gates']=gate()
        report['brier']=brier()
        report['max_abs_errors']={k:float(v) for k,v in worst.items()}
        report['sources']=hashes
        assert all(sha(p)==hashes[pathstr(p)] for p in sorted(allowed))
        report['disagreements']=0
        emit('checks.json',(json.dumps(report,indent=2,allow_nan=False)+'\n').encode())
        print(report['gates'],report['brier'],report['max_abs_errors'])
    except BaseException:
        tx=traceback.format_exc()
        raise
    finally:
        receipt=dict(start=stamp.isoformat(),args=[sys.executable,'-I','-B']+sys.argv,
            python=sys.version,numpy=np.__version__,scipy=scipy.__version__,threads=threadpoolctl.threadpool_info(),seconds=time.perf_counter()-start,
            peak_bytes=psutil.Process().memory_info().peak_wset,error=tx,hashes=hashes,
            outputs={p.name:sha(p) for p in sorted(targets-{log}) if p.exists()},opens=list(events),blocked=sum(not x['ok'] for x in events))
        with log.open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
