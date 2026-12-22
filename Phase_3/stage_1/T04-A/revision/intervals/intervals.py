"""T04-A MF-4. Python -I -B intervals.py infer, then Python -I -B intervals.py score."""
import os, pathlib, sys, csv, io, json, hashlib, datetime, time, traceback, math
from collections import Counter,defaultdict
from pathlib import Path
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
import scipy, threadpoolctl, psutil
from scipy.optimize import brentq
from scipy.integrate import quad
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
D=Path(__file__).resolve().parent
P=D.parents[1]
os.chdir(D)
job=sys.argv[1];assert job in ['infer','score']
graphs=list(map(str,range(25,55)))
targets=['geo10','geo100','fix01','strain','joint']
action='action/run01/'
datafiles=([action+'predictions.csv',action+'revealed.csv']+
           [a+g+b for g in graphs for a,b in [('pred/','.csv'),('dyn/','.csv'),('cache/','.npz'),('modal/data/','.npz')]]
           if job=='infer' else ['cases.csv',action+'cases.csv','results.csv'])
datafiles+=['manifest.csv']
allowed={P/p for p in datafiles}
events=Counter();inputs={};outputs={}
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    f=Path(os.path.abspath(os.fsdecode(args[0])))
    write=int(bool(args[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND)))
    if P.parents[2] not in f.parents and not write:return
    ok=D in f.parents or (not write and f in allowed)
    events[os.path.relpath(f,D),write,int(ok)]+=1
    if not ok:raise PermissionError(f)
def stamp():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def rows(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as fp:
        yield from csv.DictReader(fp)
def raw(name,b):
    p=Path(name)
    if p.exists():assert p.read_bytes()==b,('different output',name)
    else:
        with p.open('xb') as f:f.write(b)
    outputs[name]=sha(name)
def table(name,data,fields=None):
    v=io.StringIO();w=csv.DictWriter(v,fieldnames=fields or list(data[0]),lineterminator='\n')
    w.writeheader();w.writerows(data);raw(name,v.getvalue().encode('utf-8-sig'))
def save(name,d):raw(name,json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8'))
def check_inputs():
    manifest={r['file']:r['sha256'] for r in rows(P/'manifest.csv')}
    for f in sorted(datafiles):
        value=sha(P/f)
        if f!='manifest.csv':assert value==manifest[f],f
        inputs['../../'+f]=value
    for f in ['plan.md','intervals.py']+(['interval_sets.csv','prediction.json'] if job=='score' else []):
        inputs[f]=sha(f)
    if job=='score':
        j=json.loads(Path('prediction.json').read_text('utf8'))
        assert j['prediction']==inputs['interval_sets.csv'] and j['plan']==inputs['plan.md']
def partial_stats(y,t):
    # A single whitelisted observation and one nominated bar. No label or case identifier.
    assert y.ndim==t.ndim==1 and y.size and y.shape==t.shape
    assert np.isfinite(y).all() and np.isfinite(t).all()
    return float(t@t),float(t@y)
def posterior_set(a,b,h,u,v,mode,lo,hi,score):
    """Density w.r.t. d, on [0,.8]. Split at stationary points. No truth or alarm parameters."""
    assert a>=0 and u>=0 and 0<h<1.0000001 and 0<=mode<=.80000000000001 and 0<lo<hi<.8
    mode=min(.8,mode)
    # Absolute improvements and stationary polynomial are independent checks on the frozen point.
    c0=mode/(1-h*mode)
    peak=c0*(b-.5*a*c0)+mode*(v-.5*u*mode)
    assert abs(2*peak-score)<1e-7*max(score,1)
    def logp(x):
        dc=(x-mode)/((1-h*mode)*(1-h*x))
        return dc*(b-a*(c0+.5*dc))+(x-mode)*(v-.5*u*(x+mode))
    if u:
        roots=np.roots([u*h**3,-h*h*(3*u+v*h),3*h*(u+v*h),-a-b*h-u-3*v*h,b+v])
        turns=[float(x.real) for x in roots if abs(x.imag)<1e-8 and 0<x.real<.8]
    else:
        turns=[b/(a+h*b)] if a+h*b!=0 and 0<b/(a+h*b)<.8 else []
    breakpoints=sorted(set([0.,*turns,.8]))
    assert max(logp(q) for q in breakpoints)<1e-6
    # Integrate in d. Work only down to exp(-80) of the peak on each monotone segment.
    def superlevel(t):
        parts=[]
        for l,r in zip(breakpoints[:-1],breakpoints[1:]):
            fl=logp(l)+t;fr=logp(r)+t
            if max(fl,fr)<0:continue
            if min(fl,fr)<0:
                root=brentq(lambda x:logp(x)+t,l,r,xtol=3e-15)
                if fl<0:l=root
                else:r=root
            if l<r:parts.append((l,r))
        return parts
    def integrate(l,r):return quad(lambda x:math.exp(logp(x)),l,r,epsabs=2e-15,epsrel=2e-11,limit=100)[0]
    total=sum(integrate(*lr) for lr in superlevel(80.))
    assert total>1e-13
    def area(t):return sum(integrate(*lr) for lr in superlevel(t))/total
    level=brentq(lambda t:area(t)-.95,0.,80.,xtol=2e-12)
    pieces=[]
    for l,r in superlevel(level):
        if pieces and pieces[-1][1]==l:pieces[-1][1]=r
        else:pieces.append([l,r])
    assert pieces and all(l<r for l,r in pieces)
    # Check using direct residual factors and Gauss quadrature over the full declared domain,
    # subdivided at modes, equal-tail and HPD endpoints and relative log-density levels.
    knots=sorted(set(breakpoints+[lo,hi]+[q for p in pieces for q in p]+
                     [x for k in [2.,12.,50.,100.] for p in superlevel(k) for x in p]))
    x=np.array(knots);l=x[:-1];r=x[1:];t=l[:,None]+(r-l)[:,None]*glz
    c=t/(1-h*t)
    dens=np.exp(c*(b-.5*a*c)+t*(v-.5*u*t)-peak)
    q=(r-l)*(dens@glw)
    selected=np.zeros(len(q),bool)
    for left,right in pieces:selected|=(l>=left)&(r<=right)
    mass=float(q[selected].sum()/q.sum())
    tails=max(abs(float(q[r<=lo].sum()/q.sum())-.025),abs(float(q[l>=hi].sum()/q.sum())-.025))
    error=abs(float(q.sum()/total)-1)
    assert max(error,tails,abs(mass-.95))<1e-6,(error,tails,mass)
    width=sum(r-l for l,r in pieces)
    assert width<=hi-lo+1e-6
    return dict(components=len(pieces),sets=json.dumps(pieces,separators=(',',':')),width=width,
                endpoint_lo=int(pieces[0][0]==0.),endpoint_hi=int(pieces[-1][1]==.8),mass=mass,
                norm_error=error,tail_error=tails,stationary=len(turns),level=level)
def actname(r):
    return 'base' if r['permission']=='base' else r['permission']+'_'+r['strategy']
def infer():
    global glz,glw
    z,w=np.polynomial.legendre.leggauss(64);glz,glw=(1+z)/2,w/2
    act=defaultdict(list)
    for r in rows(P/action/'predictions.csv'):
        act[r['g']].append((actname(r),r))
    extra={(r['g'],r['row'],actname(r)):r for r in rows(P/action/'revealed.csv')}
    assert len(extra)==10800
    result=[];cache={};count=Counter()
    for g in graphs:
        arm_rows=act[g]+[(r['condition'],r) for k in ['pred','dyn'] for r in rows(P/(k+'/'+g+'.csv'))
                         if r['method']=='A0' and r['condition'] in targets]
        assert len(arm_rows)==600
        with np.load(P/f'cache/{g}.npz',allow_pickle=False) as z:
            x={k:z[k] for k in 'ids nodes p sigma T rho row delta E strain fix01 fix01_sd'.split()}
        with np.load(P/f'modal/data/{g}.npz',allow_pickle=False) as z:
            modal={k:z[k] for k in 'row valid freq_T freq_y shape_T shape_y'.split()}
        slot={str(j):i for i,j in enumerate(x['row'])}
        mslot={str(j):i for i,j in enumerate(modal['row'])}
        assert set(slot)==set(mslot) and len(slot)==40
        ids={v:i for i,v in enumerate(x['ids'])}
        p=int(x['p']);n=len(x['nodes'])
        assert np.all(x['sigma']>=.01) and np.all(x['fix01_sd']==.01)
        for name,r in arm_rows:
            row=r['row'];first=r['first']
            base=dict(g=g,row=row,arm=name,first=first,rate=r['rate'],lo=r['lo'],hi=r['hi'])
            if not first:
                assert not r['lo'] and not r['hi']
                result.append(base);continue
            i=slot[row];j=ids[first]
            h=float(x['rho'][j]);num=n if name=='geo100' else p
            lab='fix01' if name=='fix01' else 'delta'
            sd=np.sqrt(2)*(x['fix01_sd'] if name=='fix01' else x['sigma'])
            y=(x[lab][i,:num]/sd).ravel()
            t=(x['T'][j,:num]/sd).ravel()
            a,b=partial_stats(y,t)
            u=v=0.
            if name=='strain':
                aa,bb=partial_stats(x['strain'][i].ravel()/math.sqrt(50),x['E'][j].ravel()/math.sqrt(50))
                a+=aa;b+=bb
            elif name=='joint':
                z=mslot[row];mask=modal['valid'][z]
                assert mask.dtype==bool and mask.any()
                for field,active in [('freq',mask),('shape',np.repeat(mask,p))]:
                    aa,bb=partial_stats(modal[field+'_y'][z,active],modal[field+'_T'][j,active])
                    u+=aa;v+=bb
            elif name not in targets and name!='base':
                e=extra[g,row,name]
                if e['trigger']=='1':
                    k=int(e['index'])
                    assert x['nodes'][k]==e['node']
                    measured=float(e['extra_delta'])
                    template=float(x['T'][j,k,0])
                    if e['shared']=='1':
                        assert k<p
                        chol=np.linalg.cholesky([[2.,1.],[1.,2.]])*x['sigma'][0]
                        yy=np.linalg.solve(chol,[x['delta'][i,k,0],measured])[1]
                        tt=np.linalg.solve(chol,[template,template])[1]
                    else:yy,tt=measured/sd[0],template/sd[0]
                    a+=float(tt*tt);b+=float(tt*yy)
                else:assert not e['extra_delta']
            stat=(a,b,h,u,v,*[float(r[k]) for k in ('rate','lo','hi','score')])
            if stat not in cache:
                try:cache[stat]=posterior_set(*stat)
                except Exception:
                    print('failed key',g,row,name,first,stat,flush=True)
                    raise
            result.append(dict(**base,**cache[stat]));count[name]+=1
    assert len(result)==18000 and len(count)==15
    completed=[r for r in result if r['first']]
    table('interval_sets.csv',result,list(completed[0]))
    overview=dict(n=len(result),unique=len(completed),tested=len(cache),disjoint=sum(r['components']>1 for r in completed),
                  mass_error=max(abs(r['mass']-.95) for r in completed),norm_error=max(r['norm_error'] for r in completed),
                  tail_error=max(r['tail_error'] for r in completed),per_arm=count)
    save('prediction.json',dict(plan=inputs['plan.md'],prediction=outputs['interval_sets.csv'],**overview))
    return overview
def main():
    assert job in ['infer','score']
    unique=datetime.datetime.now().strftime('%Y%m%dT%H%M%S_%f')
    logdir=Path('logs');logdir.mkdir(exist_ok=True)
    base=job+'_'+unique;start=time.perf_counter()
    record=dict(start=stamp(),command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                cpu=os.environ.get('PROCESSOR_IDENTIFIER'),before=threadpoolctl.threadpool_info(),inputs=inputs,outputs={},ok=False)
    sys.addaudithook(guard)
    try:
        check_inputs()
        assert all(x['num_threads']==1 for x in record['before'])
        record['summary']=infer() if job=='infer' else score()
        record['after']=threadpoolctl.threadpool_info()
        assert all(x['num_threads']==1 for x in record['after'])
        assert all(sha(f)==v for f,v in inputs.items())
        record['ok']=True
        print(record['summary'])
    except BaseException:
        record['error']=traceback.format_exc();raise
    finally:
        obs=[dict(file=f,write=w,allowed=a,opens=n) for (f,w,a),n in sorted(events.items())]
        record.update(peak_bytes=psutil.Process().memory_info().peak_wset,seconds=time.perf_counter()-start,end=stamp(),
            opens=sum(r['opens'] for r in obs),blocked=sum(r['opens'] for r in obs if not r['allowed']))
        table('logs/'+base+'.csv',obs)
        record['outputs']=outputs.copy()
        save('logs/'+base+'.json',record)
        print('logs/'+base+'.json')
def score():
    submitted={(r['g'],r['row'],r['arm']):r for r in rows('interval_sets.csv')}
    assert len(submitted)==18000
    existing={(r['condition'],r['scope']):r for r in rows(P/'results.csv') if r['method']=='A0'}
    labels={};groups=defaultdict(list);events=[];seen=set()
    for suite,path in [('main','cases.csv'),('action',action+'cases.csv')]:
        for r in rows(P/path):
            if suite=='main' and r['method']!='A0':continue
            name=r.get('arm',r.get('condition'))
            g,row=r['g'],r['row']
            k=g,row,name
            assert k not in seen and g in graphs
            seen.add(k)
            hp=name in targets or suite=='action'
            if hp:
                z=submitted.pop(k)
                assert all(r[q]==z[q] for q in ['first','rate','lo','hi']),k
            if r['scope'] not in ['primary','strong']:continue
            d=float(r['d']);lab=r['member'],d,r['scope']
            assert labels.setdefault((g,row),lab)==lab
            alarm=float(r['score'])>float(r['cut']) and r['tol_ok']=='1' and not int(r['failed'])
            assert alarm==int(r['alarm'])
            issued=alarm and not int(r['refusal']) and int(r['group_n'])==1 and bool(r['first'])
            assert issued==int(r['issued'])
            correct=issued and r['first']==r['member']
            defined=name!='unknown'
            valid=correct and defined
            assert correct==int(r['hit']) and valid==int(r['valid'])
            assert bool(r['lo'])==bool(r['hi'])==(defined and bool(r['first']))
            if valid:
                mae=abs(float(r['rate'])-d)
                assert abs(float(r['error'])-mae)<1e-10
                lo=float(r['lo']);hi=float(r['hi']);assert 0<lo<hi<.8
            et=valid and lo<=d<=hi
            if suite=='action':assert int(r['covered'])==et
            h=hp and valid and any(l<=d<=u for l,u in json.loads(z['sets']))
            result=dict(suite=suite,arm=name,g=g,row=row,member=r['member'],d=d,scope=r['scope'],
                        alarm=int(alarm),issued=int(issued),correct=int(correct),valid=int(valid),
                        estimate=r['rate'] if valid else '',error=mae if valid else '',
                        et_width=hi-lo if valid else '',et_hi=hi if valid else '',et=int(et) if defined else '',
                        hpd_width=float(z['width']) if hp and valid else '',hpd=int(h) if hp else '',
                        hpd_endpoint=int(z['endpoint_hi']) if hp and valid else '')
            events.append(result)
            for level in (r['scope'],'d'+str(round(100*d))):
                groups[suite,name,level].append(result)
    assert len(events)==30960 and len(groups)==258 and len(labels)==720 and len(seen)==51600 and not submitted
    summary=[];comparisons=[];boot=np.random.default_rng(11).integers(0,30,(2000,30))
    def avg(values):return sum(values)/len(values) if values else ''
    def ratio(v,n):return v/n if n else ''
    for (suite,name,level),records in sorted(groups.items()):
        n=len(records)
        assert n==(360 if level in ['primary','strong'] else 180)
        assert Counter(r['g'] for r in records)=={g:n//30 for g in graphs}
        correct=sum(r['correct'] for r in records)
        hits=[r for r in records if r['valid']]
        m=len(hits)
        total=sum(r['et'] for r in hits)
        known=name!='unknown'
        out=dict(suite=suite,arm=name,level=level,n=n,correct=correct,valid=m,mae=avg([r['error'] for r in hits]),
                 et_inside=total if known else '',et_conditional=ratio(total,m),et_e2e=total/n if known else '',
                 et_width=avg([r['et_width'] for r in hits]),et_max_hi=max([r['et_hi'] for r in hits],default=''))
        summary.append(out)
        if suite=='main':
            ref=existing[name,level]
            assert (n,correct,m,total)==tuple(int(ref[q]) for q in ('n','hit','interval','inside'))
            if m:
                for old,new in [('mae_hit','mae'),('conditional_95','et_conditional'),('width95','et_width')]:
                    assert abs(float(ref[old])-out[new])<1e-10,(name,level,old)
        if name in targets or suite=='action':
            count=sum(r['hpd'] for r in hits)
            gain=sum(r['hpd'] and not r['et'] for r in hits)
            loss=sum(r['et'] and not r['hpd'] for r in hits)
            hi=sum(r['hpd_endpoint'] for r in hits)
            diffs=np.array([sum(r['hpd']-r['et'] for r in records if r['g']==g) for g in graphs])
            assert count-total==gain-loss==diffs.sum()
            limits=np.percentile(100*diffs[boot].sum(1)/n,[2.5,97.5])
            comparisons.append(dict(**out,hpd_inside=count,hpd_conditional=ratio(count,m),hpd_e2e=count/n,
                                    hpd_width=avg([r['hpd_width'] for r in hits]),hpd_at_upper=hi,
                                    gain=gain,loss=loss,delta_pp=(count-total)*100/n,lo_pp=float(limits[0]),
                                    hi_pp=float(limits[1]),graphs=30,draws=2000))
    assert len(comparisons)==90
    table('coverage.csv',summary);table('paired.csv',comparisons)
    table('scored.csv',events)
    switches=[r for r in events if r['hpd']!='' and r['et']!=r['hpd']]
    table('changes.csv',switches,fields=list(events[0]))
    assert all(r['et_inside'] in [0,''] for r in summary if r['level']=='d80')
    return dict(arms=43,rows=len(seen),single=len(events),et_groups=len(summary),hpd_groups=len(comparisons),diffs=len(switches))
if __name__=='__main__':main()
