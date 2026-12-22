"""Offline only. No model import. Open S_half after candidate and decision manifests have been checked."""
from pathlib import Path
import csv,os,sys,json,hashlib,datetime,time,io,traceback,platform
from collections import defaultdict
for k in ('OMP','OPENBLAS','MKL','NUMEXPR','BLIS'):os.environ[k+'_NUM_THREADS']='1'
D=Path(__file__).resolve().parent;B=D.parent;A=B.parent/'T03-A';R=B.parents[2]
assert Path.cwd()==D and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert sys.argv[1:] in (['open'],['verify'])
verify=sys.argv[1]=='verify'
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def sha(p):
    a=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):a.update(block)
    return a.hexdigest()
def obj(p):return json.loads(Path(p).read_bytes())
def output(p,data):
    p=Path(p)
    if verify or p.exists():assert p.read_bytes()==data,p
    else:
        with p.open('xb') as f:f.write(data)
def table(p,rows):
    f=io.StringIO(newline='');w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    output(p,f.getvalue().encode('utf-8-sig'))
def dump(p,v):output(p,json.dumps(v,allow_nan=False,ensure_ascii=False,indent=2,default=lambda x:x.tolist()).encode())
def bool0(v):
    assert v in ('0','1','True','False'),v
    return v in ('1','True')
base=B/'physical/base.csv'
proposals=[base]+[B/a/f'{s}.csv' for a in ['nn','physical'] for s in (11,29,47)]
main=B/'eval/cases.csv'; proxy=B/'proxy/evaluation/for_third.csv'
evidence=[B/'eval/checksums.json',main,B/'eval/thresholds.csv',proxy,proxy.parent/'receipt.json',B/'release/summary.json']
access=set(proposals+evidence+[Path(str(p)+'.sha256') for p in proposals]);events=[]
def guard(event,a):
    if event not in ('open','os.listdir','os.scandir','os.mkdir') or not isinstance(a[0],(os.PathLike,bytes,str)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(R):return
    w=event=='os.mkdir' or event=='open' and bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT|os.O_APPEND))
    ok=(p.is_relative_to(D) and (not w or not verify)) or not w and p in access
    events.append(dict(time=now(),event=event,path=p.relative_to(R).as_posix(),write=int(w),allowed=int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(guard)
start=time.perf_counter()
rec=dict(start=now(),command=[sys.executable,'-I','-B',*sys.argv],cpu=platform.processor(),py=sys.version,ok=False)
def lock():
    pin={p.relative_to(B).as_posix():sha(p) for p in proposals+evidence}
    for p in proposals:assert sha(p)==Path(str(p)+'.sha256').read_text().strip()
    assert all(pin[k]==v for k,v in obj(B/'release/summary.json')['files'].items())
    for p in (main,main.parent/'thresholds.csv'):assert sha(p)==obj(main.parent/'checksums.json')[p.name]
    assert sha(proxy)==obj(proxy.parent/'receipt.json')['files']['for_third']
    pin['plan']=sha('plan.md')
    access.update(A/k for k in ['manifest.csv','split.csv','private/cases.csv'])
    assert sha(A/'manifest.csv')=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'
    old={q['file']:q['sha256'] for q in read(A/'manifest.csv')}
    assert all(sha(A/k)==old[k] for k in ('split.csv','private/cases.csv'))
    return old,pin
def model(s,old):
    g=s['g'];tag=s['tag']
    assert s['role']==('train' if int(g)<25 else 'dev') and tag.startswith(s['role']+'_') and Path(tag).name==tag
    src=R/'Phase_2/stage_2/02/learning'/s['role']/tag/'main_x.npz'
    fn='registry/'+g+'.npz'
    access.update((src,A/fn))
    assert sha(src)==s['inputs_sha'] and sha(A/fn)==old[fn]
    with np.load(src,allow_pickle=False) as z:f=z['H__basis__S_half_F'].ravel()
    with np.load(A/fn,allow_pickle=False) as z:
        x={k:z[k] for k in 'xyz_m connectivity fixed free force member_ids length_m E_Pa area_m2 pick base rho'.split()}
    ij=x['connectivity'];xyz=x['xyz_m'];m=len(ij);free=x['free']
    L=x['length_m'];k=x['E_Pa']*x['area_m2']/L
    v=(xyz[ij[:,1]]-xyz[ij[:,0]])/L[:,None]
    b=sp.csr_matrix((np.c_[-v,v].ravel(),(3*ij[:,:,None]+np.arange(3)).ravel(),np.arange(0,6*m+1,6)),shape=(m,xyz.size))[:,free]
    fac=lambda stiff:splu((b.T@sp.diags(stiff)@b).tocsc())
    sl=np.searchsorted(free,3*x['pick']+2);F=f[free]
    assert np.array_equal(free[sl],3*x['pick']+2)
    force=x['force'].reshape(2,-1).T[free]
    lu=fac(k);u=lu.solve(F);h=u[sl]*1000;N=k*(b@u)
    assert norm(b.T@N-F)<1e-9*norm(F)
    residual=lambda a,q:norm(q-a@np.linalg.lstsq(a,q,rcond=None)[0])
    rf=residual(force,F)/norm(F);rz=residual(x['base'],h)
    # Adjoint sensor matrix. Only compute interaction flexibilities for actual pairs.
    r=x['rho'];I=np.zeros((len(F),len(sl)));I[sl,np.arange(len(sl))]=1.
    V=(b@lu.solve(I))*1000.
    T=V*N[:,None]
    index={v:i for i,v in enumerate(x['member_ids'])};pairs={}
    def pred(keys,losses):
        if not keys:return np.zeros_like(h)
        assert len(keys)==len(losses) and len(set(keys))==len(keys) and all(0<=d<=.80000000000001 for d in losses)
        i=index[keys[0]];d=losses[0];c=d/(1-r[i]*d)
        if len(keys)==1:return c*T[i]
        j=index[keys[1]];z=losses[1];e=z/(1-r[j]*z)
        ab=tuple(sorted((i,j)))
        if ab not in pairs:
            sol=lu.solve(b.getrow(i).toarray().ravel())
            pairs[ab]=float((b.getrow(j)@sol)[0])
        a=pairs[ab];den=1.-k[i]*k[j]*a*a*c*e
        assert den>1e-10
        return (T[i]*c+T[j]*e+a*c*e*(V[i]*k[i]*N[j]+V[j]*k[j]*N[i]))/den
    err=[]
    for mi,rates in [([0],[.1]),([m//2],[.25]),([m-1],[.8]),([0,m//2],[.25,.1]),([1,m-1],[.8,.5])]:
        k0=k.copy();k0[mi]*=1.-np.array(rates)
        ref=(fac(k0).solve(F)-u)[sl]*1000
        e=norm(pred(tuple(x['member_ids'][mi]),rates)-ref)
        assert e<=1.e-8+1e-6*norm(ref),(g,mi,e)
        err.append(e)
    return h,pred,dict(g=g,tag=tag,load='S_half',free_force_ratio=rf,rank=int(np.linalg.matrix_rank(np.c_[force,F])),visible_resid_mm=rz,
        independent=int(rf>1.e-10 and rz>1.e-8),n_direct=len(err),max_direct_err_mm=max(err),healthy_z_norm_mm=norm(h))
def run():
    old,pin=lock();cases={(q['g'],q['row']):q for q in read(A/'private/cases.csv')}
    split=list(read(A/'split.csv'));assert len(split)==55 and len(cases)==6211
    members={}
    for s in split:
        fn='registry/'+s['g']+'.npz';access.add(A/fn)
        assert sha(A/fn)==old[fn]
        with np.load(A/fn,allow_pickle=False) as z:members[s['g']]=set(z['member_ids'].tolist())
    predictions=defaultdict(list);skipped=0
    for file,n in [(main,158600),(proxy,26400)]:
        count=0;keys=set()
        for q in read(file):
            count+=1;g=q['g'];j=q['row'];t=cases[g,j]
            method=q['method'];seed=q['seed']
            kk=(g,j,method,seed)
            assert kk not in keys and t['pool'] in ('dev','held') and t['noise']!='clean'
            keys.add(kk)
            if file==main:
                assert q['fold']==t['fold'] and q['pool']==t['pool'] and q['noise']==t['noise']
                assert int(q['eval_fold']) in (-1,int(t['fold'])) and int(q['cal_fold'])==(int(t['fold'])+1)%3
            else:assert t['pool']=='dev' and method.startswith('D_')
            one=bool0(q['issued']);two=bool0(q.get('pair_issued') or '0')
            assert not (one and two)
            rods=tuple(q['pair_first'].split('|')) if two else (q['first'],) if one else ()
            ds=tuple(map(float,q['pair_rates'].split('|'))) if two else (float(q['rate']),) if one else ()
            assert len(rods)==len(ds)==len(set(rods))==int(one)+2*int(two)
            assert set(rods)<=members[g] and all(0<=d<=.80000000000001 for d in ds)
            assert not rods or bool0(q['alarm']) and not bool0(q.get('refusal','0'))
            if t['kind']=='bias':
                skipped+=1;continue
            predictions[g].append((j,method,seed,rods,ds,bool0(q['top_hit']),bool0(q['alarm'])))
        assert count==n,(file,count)
    assert skipped==20700 and len(predictions)==55
    for s in split:
        g=s['g'];dev=s['role']=='dev'
        assert len(predictions[g])==(56*80 if dev else 46*26)
    assert all(sha(B/k)==v for k,v in pin.items() if k!='plan')
    if Path('opening.json').exists() or verify:
        old_lock=obj('opening.json')
        assert old_lock['bound']==pin and old_lock['script']==sha(__file__)
    else:dump('opening.json',dict(time=now(),bound=pin,script=sha(__file__)))
    graphs=[];summ=defaultdict(list)
    buf=io.StringIO(newline='');w=csv.writer(buf)
    w.writerow('g row method seed pool noise scope independent alarm submitted exact top_hit weak reference_inc_mm reference_total_mm pred_error_inc_mm pred_error_total_mm healthy_error_inc_mm healthy_error_total_mm better worse'.split())
    count=0
    for s in split:
        g=s['g'];t0=time.perf_counter()
        h,pred,info=model(s,old)
        graphs.append(info);cache={}
        for j,method,seed,rods,ds,top,alarm in predictions[g]:
            q=cases[g,j];d=float(q['d'])
            scope=q['kind'] if q['kind']!='single' else 'primary' if d in (.1,.25) else 'strong' if d in (.5,.8) else 'continuous'
            targets=tuple(t for t in (q['member'],q['member2']) if t)
            if j not in cache:cache[j]=pred(targets,(d,float(q['d2']))[:len(targets)])
            exact=int(bool(targets) and set(targets)==set(rods))
            actual=cache[j];est=pred(rods,ds)
            ni=norm(actual);nt=norm(actual+h);ei=norm(actual-est);et=norm((h+actual)-(h+est));nh=norm((h+actual)-h)
            better=int(ei<ni and et<nh);worse=int(ei>ni and et>nh)
            weak=int(np.max(abs(actual))<.01)
            assert np.isfinite(ei+et+ni+nt) and (rods or not better and not worse)
            record=(method,seed,q['pool'],q['noise'],scope,info['independent'])
            w.writerow((g,j,*record,int(alarm),len(rods),exact,int(top),weak,ni,nt,ei,et,ni,nh,better,worse))
            summ[record].append((bool(rods),exact,int(top),weak,ni,ei,et,better,worse));count+=1
        rec.setdefault('times',{})[g]=time.perf_counter()-t0
    assert count==164300
    rows=[]
    for key,v in sorted(summ.items()):
        send,exact,top,weak,ni,ei,et,b,worse=np.array(v).T
        sm=weak.astype(bool)
        rows.append(dict(zip('method seed pool noise scope independent'.split(),key),n=len(v),issued=int(send.sum()),exact=int(exact.sum()),top=int(top.sum()),
            better=int(b.sum()),worse=int(worse.sum()),exact_better=int(exact@b),exact_no_improve=int(exact@(1-b)),
            other_better=int((1-exact)@b),other_no_improve=int((1-exact)@(1-b)),weak=int(sm.sum()),weak_improved=int(b[sm].sum()),
            weak_mean_abs_mm=float(ei[sm].mean()) if sm.any() else '',weak_max_abs_mm=float(ei[sm].max()) if sm.any() else '',
            mean_inc_healthy_mm=ni.mean(),mean_inc_error_mm=ei.mean(),mean_total_error_mm=et.mean()))
    output('cases.csv',buf.getvalue().encode('utf-8-sig'))
    table('cross.csv',rows);table('graphs.csv',graphs)
    return dict(rows=count,no_defined_third=skipped,independent=sum(q['independent'] for q in graphs),direct=sum(q['n_direct'] for q in graphs),
        max_direct_error_mm=max(q['max_direct_err_mm'] for q in graphs),outputs={k:sha(k) for k in ('opening.json','graphs.csv','cases.csv','cross.csv')})
try:
    import numpy as np,scipy,scipy.sparse as sp,psutil,threadpoolctl
    from scipy.sparse.linalg import splu
    from numpy.linalg import norm
    def th():
        np.eye(2)@np.eye(2)
        t=threadpoolctl.threadpool_info()
        assert t and all(q['num_threads']==1 for q in t)
        return t
    rec.update(before=th(),versions=[np.__version__,scipy.__version__],script=sha(__file__))
    result=run()
    dump('summary.json',result)
    rec.update(after=th(),ok=True,result=result)
    print(result)
except BaseException:
    rec['error']=traceback.format_exc();raise
finally:
    rec.update(seconds=time.perf_counter()-start,end=now(),events=len(events),blocked=sum(not r['allowed'] for r in events))
    if 'psutil' in globals():rec.update(peak=psutil.Process().memory_info().peak_wset)
    if not verify:
        n=datetime.datetime.now().strftime('%H%M%S_%f')
        table('access_'+n+'.csv',events.copy());dump('process_'+n+'.json',rec)
    assert not rec['blocked']
