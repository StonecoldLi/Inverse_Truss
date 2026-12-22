r"""Independent frozen delta replay. Run from anywhere with D:\anaconda\python.exe -I -B check.py."""
import os
for env in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[env] = "1"
import csv, hashlib, io, json, math, platform, sys, time, traceback
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.special import expit, logsumexp, ndtri, roots_legendre
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
A, B, R = 'T03-A','T03-B','T03-B_Revision'
pins = {A:'b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7',
        B:'09bbb38aea5e10d9a8fb4ba789227c5be57aeb1178a95dea92979128131f0b5f',
        R:'c5403791a92edd29f578c5d879e53d5056fdfcde9f3186baf16dd10841b5179b'}
index, sources, outputs = {}, {}, {}
errors = defaultdict(float)
checks = Counter()
def digest(buf): return hashlib.sha256(buf).hexdigest()
def csvrows(buf): return csv.DictReader(io.StringIO(buf.decode('utf-8-sig'),newline=''))
def initialize():
    for name, expected in pins.items():
        addr=name+'/manifest.csv'
        buf=(STAGE/addr).read_bytes()
        assert digest(buf)==expected, addr
        sources[addr]=expected
        index[name]={r['file']:r['sha256'] for r in csvrows(buf)}
def read(root,name):
    expected=index[root][name]
    addr=root+'/'+name
    buf=(STAGE/addr).read_bytes()
    assert digest(buf)==expected,addr
    sources[addr]=expected
    return buf
def rows(root,name): return csvrows(read(root,name))
def write(name,data):
    buf=io.StringIO(newline='')
    out=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(data)
    b=buf.getvalue().encode("utf-8-sig")
    p=HERE/name
    if p.exists():
        assert p.read_bytes()==b, f'Different prior output {name}. Use a fresh directory.'
    else:
        with p.open('xb') as f: f.write(b)
    outputs[name]=digest(b)
def near(k,x,y,tol=1e-8):
    checks[k]+=1
    if x is None:
        assert y in ('','nan'),(k,x,y)
        return
    err=abs(float(x)-float(y))
    assert err<=tol,(k,x,y,err)
    errors[k]=max(errors[k],err)
def unique(t,k,q):
    assert k not in t,k
    t[k]=q
def key(r): return r['g'],int(r['row']),r['method'],int(r['seed'])
def log(msg):
    print(msg,flush=True)
    runlog.write(datetime.now(timezone.utc).isoformat()+' '+msg+'\n')
    runlog.flush()

# Integrate in d directly, using absolute d bounds and centered exponents. The contour
# with log drop 64 only limits the vectorized integrals, not the scalar interval audit.
nu,nw=roots_legendre(64)
nu=(nu+1)/2
nw=nw/2
def log_evidences(a,b,rho):
    c=np.clip(np.divide(b,a,out=np.zeros_like(b),where=a>0),0,.8/(1-.8*rho))
    grad=b-a*c
    gap=128/np.maximum(np.hypot(grad,np.sqrt(128*a))+np.abs(grad),1e-100)
    d0=c/(1+rho*c)
    tot_u=np.zeros_like(a)
    tot_m=np.zeros_like(a)
    for end in (np.maximum(0,c-gap),np.minimum(.8/(1-.8*rho),c+gap)):
        span=end/(1+rho*end)-d0
        d=d0[:,None]+span[:,None]*nu
        dx=d/(1-rho[:,None]*d)-c[:,None]
        pdf=np.exp(dx*(grad[:,None]-.5*a[:,None]*dx))
        x=d/.8
        tot_u+=np.abs(span)*(pdf@nw)
        tot_m+=np.abs(span)*((pdf*(.1+37.8*x*(1-x)**5))@nw)
    peak=c*(b-.5*a*c)
    assert min(tot_m.min(),tot_u.min())>0
    return peak+np.log(tot_u/.8),peak+np.log(tot_m/.8)

def panel(g,meta):
    with np.load(io.BytesIO(read(A,'registry/'+g+'.npz')),allow_pickle=False) as f:
        t,rho,ids,roles,sig=(f[k] for k in ('T','rho','member_ids','member_role','sigma'))
    with np.load(io.BytesIO(read(A,'replay/'+g+'.npz')),allow_pickle=False) as f:
        assert set(f.files)=={'delta_mm','valid','sigma_mm'}
        y,ok,scale=(f[k] for k in ('delta_mm','valid','sigma_mm'))
    m=len(ids)
    assert len(set(ids))==m==int(meta['members']) and len(rho)==len(roles)==m
    assert t.shape==(m,int(meta['p']),2) and t.shape[1:]==y.shape[1:] and y.shape==ok.shape
    assert ok.dtype==np.bool_ and ok.all() and np.isfinite(y).all() and np.isfinite(t).all()
    assert scale.shape==(len(y),2) and ((scale==sig).all(1)|(scale==.01).all(1)).all()
    assert np.all((rho>0)&(rho<=1.0000001))
    cc=Counter(roles)
    assert set(cc)=={'upper_chord','lower_chord','web'}
    return t,rho,{w:i for i,w in enumerate(ids)},np.log([1/(3*cc[k]) for k in roles]),y,scale

def odds(lu,lm,lp,screens):
    m=len(lu)
    base=math.log(m)
    full_u=expit(logsumexp(lu)-base)
    full_m=expit(logsumexp(lm)-base)
    full_role=expit(logsumexp(lm+lp))
    tails={}
    for k,ix in screens.items():
        inside=np.zeros(m,dtype=bool)
        inside[ix]=True
        li,lo=logsumexp(lu[inside]),logsumexp(lu[~inside])
        # Compute each event directly, including very small outside tails.
        z=logsumexp([base,li,lo])
        p=expit(li-base)
        tail=np.exp(lo-z)
        cond_tail=expit(lo-li)
        near('posterior partition',p*(1-tail)+tail,full_u,1e-9)
        near('outside given damage',cond_tail*full_u,tail,1e-9)
        tails[k]=(p,tail,cond_tail)
    return (full_u,full_m,full_role),tails

# Scalar adaptive integration over the whole physical domain; there is no
# parameter-transformation Jacobian, and no access to the true damage rate.
labs=('ET_U','HPD_U','ET_M','pivot')
def intervals(a,b,rho):
    assert a>1e-30
    c=max(0.,min(b/a,.8/(1-.8*rho)))
    mode=min(.8,c/(1+rho*c))
    def drop(d):
        z=d/(1-rho*d)-c
        return z*(.5*a*z+a*c-b)
    def root(f,l,r):return brentq(f,l,r,xtol=5e-16,rtol=1e-15)
    def region(k):
        if k==0:return mode,mode
        fun=lambda d:drop(d)-k
        return (0. if drop(0.)<=k or mode==0. else root(fun,0.,mode),
                .8 if drop(.8)<=k or mode==.8 else root(fun,mode,.8))
    points=sorted({mode,*region(1.),*region(12.),*region(50.)})
    def uni(d):return math.exp(-drop(d))
    def mix(d):
        x=d/.8
        return uni(d)*(.1+37.8*x*(1-x)**5)
    def integral(l,h,fn):
        if l>=h:return 0.
        return quad(fn,l,h,points=[x for x in points if l<x<h],epsrel=2e-11,epsabs=1e-16,limit=150)[0]
    total=integral(0,.8,uni)
    def et(fn,norm):
        def quant(p):
            return root(lambda x:integral(0,x,fn)/norm-p,0.,.8)
        return quant(.025),quant(.975)
    def mass(k):
        l,h=region(k)
        return integral(l,h,uni)/total
    cut=root(lambda k:mass(k)-.95,0.,min(50.,max(drop(0.),drop(.8))))
    hpd=region(cut)
    near('HPD mass',mass(cut),.95,2e-7)
    ci=ndtri(.975)/math.sqrt(a)
    lower=max(0.,b/a-ci)
    upper=min(.8/(1-.8*rho),b/a+ci)
    pivot=(lower/(1+rho*lower),.8 if upper==.8/(1-.8*rho) else upper/(1+rho*upper)) if lower<=upper else (None,None)
    tm=integral(0,.8,mix)
    return dict(zip(labs,[et(uni,total),hpd,et(mix,tm),pivot])),(math.log(total/.8), math.log(tm/.8)),c*(b-.5*a*c)

lists=[('C10',s) for s in (11,29,47)]+[('P10',0)]
fields={'A0':0,'UAll':0,'U3':0,'M3':1,'Role3':2}
methods=[(m,0) for m in [*fields,'M10']]+lists+[(m,s) for m in ('R3','R10') for s in (11,29,47)]
def submissions(meta):
    screen={}
    empty=set()
    for p in ('base','11','29','47'):
        for r in rows(B,f'physical/{p}.csv'):
            g,j,m,s=k=key(r)
            if g not in meta or (m,s) not in lists or int(r['eval_fold']) not in (-1,int(meta[g]['fold'])):continue
            if int(r['candidates'])==0:
                assert not r['screen']
                empty.add(k)
                continue  # all requested rows must have exactly ten distinct nominees
            assert r['prob_scope']=='conditional' and len(set(r['screen'].split('|')))==int(r['candidates'])==10
            unique(screen,k,(r['screen'].split('|'),r['prob'],r['tail_prob']))
    submissions={}
    for name,p in [(B,'eval/cases.csv'),(R,'evaluation/cases.csv')]:
        for r in rows(name,p):
            if r['g'] not in meta or r['kind'] not in ('healthy','single'):continue
            g,j,m,s=k=key(r)
            if (m,s) not in methods:continue
            assert r['fold']==meta[g]['fold'] and r['pool']=='dev' and r['failed']=='0'
            assert ((float(r['score'])>float(r['cut'])) and bool(int(r['tol_ok'])))==bool(int(r['alarm']))
            assert (bool(int(r['alarm'])) and int(r['group_n'])==1 and bool(r['first']))==bool(int(r['issued']))
            unique(submissions,k,{n:r.get(n,'') for n in 'first rate alarm issued lo hi prob brier hit l1'.split()})
    assert len(submissions)==2160*16 and empty.isdisjoint(submissions)
    assert sum(key in screen for key in submissions)==8640
    log(f'{len(empty)} empty shortlists outside scoring, zero inside requested cases')
    return submissions,screen

def recalc(meta,sub,screen):
    probs={}
    iv={}
    count=0
    for g,data in sorted(meta.items()):
        t,rho,ids,lp,y,scale=panel(g,data)
        js=sorted(j for h,j,m,s in sub if h==g and m=='A0')
        assert len(js)==72
        for j in js:
            sc=math.sqrt(2)*scale[j]
            u=(t/sc).reshape(len(t),-1)
            a=np.sum(u*u,axis=1)
            b=u@((y[j]/sc).ravel())
            lu,lm=log_evidences(a,b,rho)
            count+=len(u)
            nominee={k:[ids[w] for w in screen[(g,j,*k)][0]] for k in lists}
            ff,tt=odds(lu,lm,lp,nominee)
            probs[g,j]=(ff,tt)
            for m,s in methods:
                k=g,j,m,s
                r=sub[k]
                if m in fields:
                    near('prob '+m,ff[fields[m]],r['prob'])
                if (m,s) in lists:
                    p,tail,_=tt[m,s]
                    near('prob conditional',p,screen[k][1])
                    near('prob frozen evaluation',p,r['prob'])
                    near('prob outside',tail,screen[k][2])
                if int(r['issued']):
                    i=ids[r['first']]
                    state=g,j,i
                    if state not in iv:
                        result,logs,peak=intervals(float(a[i]),float(b[i]),float(rho[i]))
                        near('log BF uniform vs adaptive',lu[i],logs[0]+peak,1e-6)
                        near('log BF mixed vs adaptive',lm[i],logs[1]+peak,1e-6)
                        iv[state]=result
                    r['iv']=iv[state]
                    if r['lo']:
                        for x,y0 in zip(r['iv']['ET_U'],[r['lo'],r['hi']]):near('frozen ET endpoints',x,y0)
        if (int(g)-24)%5==0:log(f'graphs through {g}, rows {len(probs)}, rod likelihoods {count}')
    return probs,count

def checked_table(name, records, by, fields_to_check, counts=''):
    ref={tuple(r[k] for k in by.split()):r for r in rows(R,name)}
    assert len(records)==len(ref),(name,len(records),len(ref))
    for r in records:
        old=ref.pop(tuple(str(r[k]) for k in by.split()))
        for k in counts.split():
            assert int(old[k])==r[k],(name,k,old[k],r[k])
        for k in fields_to_check.split():
            near(name+' summaries',r[k],old[k])
    assert not ref

def bins(z,base,output,condition=False):
    for k in range(10):
        vals=[(p,t) for p,t in z if min(9,math.floor(10*p))==k]
        pred=np.mean([p for p,t in vals]) if vals else None
        observed=np.mean([t for p,t in vals]) if vals else None
        col='prediction' if condition else 'pred'
        output.append(dict(base,bin=k,n=len(vals),observed=observed,**{col:pred}))

def probabilities(labels,probs,screen,sub):
    old={key(r):r for r in rows(R,'review/conditional_rows.csv')}
    assert len(old)==8640
    full=[]
    cand=[]
    for (g,j),r in sorted(labels.items()):
        f,t=probs[g,j]
        target=r['target']
        base=dict(g=g,row=j,noise=r['noise'],scope=r['scope'],target=target)
        full.append(dict(base,U=f[0],M=f[1],Role=f[2]))
        for m,i in fields.items():
            near('full Brier', (f[i]-target)**2, sub[g,j,m,0]['brier'])
        for (m,s),(p,tail,t1) in t.items():
            k=g,j,m,s
            included=int(not target or r['member'] in screen[k][0])
            a=old.pop(k)
            assert a['noise']==r['noise'] and a['scope']==r['scope'] and int(a['target'])==target
            assert included==int(a['included'])
            for x,y in [(p,'prob'),(tail,'tail_prob'),(f[0],'prob_all'),(f[0],'restored')]:
                near('revision '+y,x,a[y])
            cand.append(dict(base,method=m,seed=s,included=included,conditional=p,
                             outside=tail,outside_given_damage=t1,full=f[0]))
    assert not old
    tb=[]; tails=[]; bc=[]; bf=[]; fb=[]
    for noise in ['main','fixed']:
        for scope in ['primary','strong']:
            keep=lambda r:r['noise']==noise and r['scope'] in (scope,'healthy')
            nominal=dict(noise=noise,scope=scope)
            for m,idx in fields.items():
                col=['U','M','Role'][idx]
                z=[(r[col],r['target']) for r in full if keep(r)]
                assert len(z)==720 and sum(t for p,t in z)==360
                summary=dict(nominal,method=m,prior=col)
                bins(z,summary,bf)
                fb.append(dict(summary,n=720,damage=360,brier=np.mean([(p-t)**2 for p,t in z])))
            for m,s in lists:
                h=[r for r in cand if r['method']==m and r['seed']==s and keep(r)]
                dh=[u for u in h if u['target']]
                z=[(u['conditional'],u['target']) for u in h if u['included']]
                n=len(z)
                pr=sum(t for p,t in z)/n
                assert len(h)==720 and len(dh)==360 and sum(t==0 for p,t in z)==360
                summary=dict(nominal,method=m,seed=s)
                bins(z,summary,bc,True)
                tb.append(dict(summary,n=n,nH0=360,nH1=n-360,outside=720-n,
                         brier_conditional=np.mean([(p-t)**2 for p,t in z]),event_base_rate=pr,
                         empirical_constant_brier=pr*(1-pr),mean_predicted=np.mean([p for p,t in z]),
                         brier_damage=np.mean([(1-p)**2 for p,t in z if t]),
                         brier_healthy=np.mean([p**2 for p,t in z if not t]),
                         damage_n=len(dh),observed_miss=(720-n)/360,
                         median_outside=np.median([u['outside'] for u in dh]),
                         median_outside_given_damage=np.median([u['outside_given_damage'] for u in dh]),
                         mean_outside_given_damage=np.mean([u['outside_given_damage'] for u in dh])))
        for scope in ['healthy','primary','strong']:
            for m,s in lists:
                z=[r for r in cand if (r['noise'],r['scope'],r['method'],r['seed'])==(noise,scope,m,s)]
                assert len(z)==360
                for part,flag in [('all',None),('inside',1),('outside',0)]:
                    out=np.array([r['outside'] for r in z if flag is None or r['included']==flag])
                    if len(out):
                        q=np.quantile(out,[.05,.5,.95])
                        tails.append(dict(noise=noise,scope=scope,method=m,seed=s,part=part,n=len(out),
                                          mean=out.mean(),p05=q[0],median=q[1],p95=q[2],
                                          over_half=sum(out>.5),over_95=sum(out>.95)))
    ck='method seed noise scope'
    checked_table('review/conditional.csv',tb,ck,'brier_conditional event_base_rate empirical_constant_brier mean_predicted brier_damage brier_healthy','n nH0 nH1 outside')
    checked_table('review/tail.csv',tails,ck+' part','mean p05 median p95','n over_half over_95')
    checked_table('review/conditional_bins.csv',bc,ck+' bin','prediction observed','n')
    checked_table('evaluation/reliability.csv',bf,'method noise scope bin','pred observed','n')
    write('paired_events.csv',cand)
    write('event_summary.csv',tb)
    write('full_posterior.csv',full)
    write('full_brier.csv',fb)

def coverage(labels,sub):
    raw={}
    grouped=defaultdict(list)
    a0=[]
    states=set()
    issued_frozen=0
    for r in rows(R,'posterior/cases.csv'):
        g,j,m,s=k=key(r)
        unique(raw,k,r)
        p=sub[k]
        truth=labels[g,j]
        d=truth['d']
        assert truth['target']==1 and truth['member']==r['member'] and d==float(r['d'])
        assert r['scope']==truth['scope'] and r['noise']==truth['noise']
        assert all(r[v]==p[v] for v in ('alarm','issued','first','hit'))
        issue=int(p['issued'])
        hit=int(issue and p['first']==truth['member'])
        assert hit==int(r['hit'])
        line=dict(g=g,row=j,noise=r['noise'],scope=r['scope'],d=d,member=r['member'],alarm=p['alarm'],
                  first=p['first'],issued=issue,hit=hit,rate=p['rate'] if issue else '')
        err=abs(d-float(p['rate'])) if hit else None
        l1=err if hit else d+(float(p['rate']) if issue else 0.)
        near('all-case L1',l1,p['l1'])
        line.update(mae_if_hit=err,l1=l1)
        if issue:
            states.add((g,j,p['first']))
            issued_frozen+=int(m in ('A0','P10','C10'))
        for label in labs:
            lo,hi=p['iv'][label] if issue else (None,None)
            width=hi-lo if hi is not None else None
            covered=int(hit and lo is not None and lo<=d<=hi)
            for v,x in [('lo',lo),('hi',hi),('width',width),('covered',covered if issue else None)]:
                near(label+' '+v,x,r[label+'_'+v])
            grouped[m,s,r['noise'],d,label].append((issue,hit,width,covered,hi==.8))
            line.update({label+'_lo':lo,label+'_hi':hi,label+'_covered':covered})
        if m=='A0':a0.append(line)
    assert len(raw)==23040 and len(a0)==1440 and len(states)==1741 and issued_frozen==1997
    summary=[]
    for (m,s,noise,d,label),v in sorted(grouped.items()):
        assert len(v)==180
        issued=sum(x[0] for x in v)
        n=sum(x[1] for x in v)
        cover=sum(x[3] for x in v)
        wh=[x[2] for x in v if x[1] and x[2] is not None]
        wi=[x[2] for x in v if x[2] is not None]
        summary.append(dict(method=m,seed=s,noise=noise,d=d,interval=label,n=len(v),issued=issued,correct=n,covered=cover,
                            conditional=cover/n if n else None,e2e=cover/len(v),
                            mean_width_hit=np.mean(wh) if wh else None,median_width_hit=np.median(wh) if wh else None,
                            mean_width_issued=np.mean(wi) if wi else None,empty=n-len(wh),
                            upper_endpoint_hit=sum(x[4] for x in v if x[1])))
    checked_table('posterior/by_rate.csv',summary,'method seed noise d interval','conditional e2e mean_width_hit median_width_hit mean_width_issued','n issued correct covered empty upper_endpoint_hit')
    main=[r for r in a0 if r['noise']=='main' and r['scope']=='primary']
    hit=[r for r in main if r['hit']]
    log(f'A0 main primary hits {len(hit)}/{len(main)}, MAE(hit) {np.mean([r["mae_if_hit"] for r in hit])}, all-case L1 {np.mean([r["l1"] for r in main])}')
    log(f'{len(raw)} damage interval rows, {len(states)} unique issued states, {issued_frozen} original issued ET intervals')
    write('A0_cases.csv',a0)
    write('coverage.csv',summary)

def score(meta,sub,screen,probs):
    labels={}
    for q in rows(A,'private/cases.csv'):
        if q['pool']!='dev' or q['kind'] not in ('single','healthy'):continue
        g,j=q['g'],int(q['row'])
        assert q['parent']==meta[g]['parent'] and q['fold']==meta[g]['fold']
        d=float(q['d'])
        target=int(q['kind']=='single')
        assert target==int(bool(q['member']))==int(d>0) and not q['member2'] and d in (0.,.1,.25,.5,.8)
        scope='healthy' if not target else 'primary' if d<=.25 else 'strong'
        unique(labels,(g,j),dict(noise=q['noise'],member=q['member'],d=d,target=target,scope=scope))
    assert set(labels)==set(probs) and len(labels)==2160
    probabilities(labels,probs,screen,sub)
    coverage(labels,sub)

def main():
    initialize()
    meta={r['g']:r for r in rows(A,'split.csv') if r['role']=='dev'}
    assert sorted(meta)==list(map(str,range(25,55)))
    sub,screen=submissions(meta)
    log('validated metadata, received frozen outputs')
    probs,n= recalc(meta,sub,screen)
    log(f'completed all likelihoods and intervals {dict(checks)}, {dict(errors)}')
    score(meta,sub,screen,probs)
    return n

if __name__=='__main__':
    assert sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__
    start=time.perf_counter()
    suffix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    logfile=HERE/('check_'+suffix+'.log')
    with logfile.open('x',encoding='utf-8') as runlog,threadpool_limits(limits=1):
        info=threadpool_info()
        try:
            assert info and all(x['num_threads']==1 for x in info)
            cmd=[sys.executable,'-I','-B',str(Path(__file__).resolve())]
            log(json.dumps(dict(command=cmd,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                                threads=info,code=digest(Path(__file__).read_bytes())),ensure_ascii=False))
            n=main()
            log('PASS seconds=%.3f'%(time.perf_counter()-start))
        except BaseException:
            traceback.print_exc(file=runlog)
            raise
    record=dict(code=digest(Path(__file__).read_bytes()),inputs=sources,outputs=outputs,log={logfile.name:digest(logfile.read_bytes())},
                elapsed_s=time.perf_counter()-start,rod_likelihoods=n,n_checks=checks,max_abs_diff=errors)
    with (HERE/('receipt_'+suffix+'.json')).open('x',encoding='utf8') as f:
        json.dump(record,f,indent=2,sort_keys=True,ensure_ascii=False)
