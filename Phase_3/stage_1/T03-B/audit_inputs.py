"""Standalone read-only check of paired noise and frozen deltas, including excluded controls."""
import os,sys,time,csv,json,io,datetime,hashlib,traceback,platform
from pathlib import Path
from collections import defaultdict
for k in ('OMP','OPENBLAS','MKL','NUMEXPR','BLIS'):os.environ[k+'_NUM_THREADS']='1'
D=Path(__file__).resolve().parent;A=D.parent/'T03-A';R=D.parents[2]
assert Path.cwd()==D and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert sys.argv[1:] in (['create'],['verify'])
verify=sys.argv[1]=='verify';O=D/'input_check'
names={str(k).zfill(2) for k in range(55)}
allowed={A/f for f in ('manifest.csv','private/cases.csv','delta_pins.json')}|{A/p/(g+'.npz') for g in names for p in ('registry','replay')}
events=[];start=time.perf_counter();now=lambda:datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def guard(ev,a):
    if ev not in ('open','os.scandir','os.listdir','os.mkdir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(R):return
    w=ev=='os.mkdir' or ev=='open' and bool(a[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_TRUNC))
    ok=(not w and (p in allowed or p==D or p==Path(__file__))) or (p.is_relative_to(O) and not(verify and w))
    events.append((now(),ev,p.relative_to(R).as_posix(),int(w),int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(guard)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def output(name,s):
    p=O/name
    if verify or p.exists():assert p.read_bytes()==s
    else:
        if not O.exists():O.mkdir()
        with p.open('xb') as f:f.write(s)
def save(name,fields,v):
    out=io.StringIO(newline='');w=csv.writer(out);w.writerow(fields);w.writerows(v)
    output(name,out.getvalue().encode('utf-8-sig'))
def main():
    assert sha(A/'manifest.csv')=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'
    pins={q['file']:q['sha256'] for q in read(A/'manifest.csv')}
    for p in sorted(allowed-{A/'manifest.csv'}):assert sha(p)==pins[p.relative_to(A).as_posix()]
    groups=defaultdict(list)
    for r in read(A/'private/cases.csv'):groups[r['g']].append(r)
    out=[];total=0;positive=0;negative=0
    for g in sorted(names):
        with np.load(A/'registry'/(g+'.npz'),allow_pickle=False) as data:
            x={k:data[k] for k in data.files if k in 'pick force xyz_m length_m E_Pa area_m2 free connectivity member_ids fixed sigma base T rho alt_base alt_T alt_rho unseen_base unseen_T unseen_rho'.split()}
        with np.load(A/'replay'/(g+'.npz'),allow_pickle=False) as data:v=dict(data)
        assert set(v)=={'delta_mm','valid','sigma_mm'} and v['valid'].all() and v['valid'].shape==v['delta_mm'].shape
        ij=x['connectivity'];m=len(ij);xyz=x['xyz_m'];free=x['free'];L=x['length_m']
        a=(xyz[ij[:,1]]-xyz[ij[:,0]])/L[:,None]
        mat=sp.csr_matrix((np.c_[-a,a].ravel(),(3*ij[:,:,None]+np.arange(3)).ravel(),np.arange(0,6*m+1,6)),shape=(m,xyz.size))[:,free]
        k=x['area_m2']*x['E_Pa']/L;F=x['force'].reshape(2,-1).T[free];sl=np.searchsorted(free,3*x['pick']+2)
        def direct(cols,ds):
            w=k.copy();w[cols]*=1.-np.array(ds)
            return splu((mat.T@sp.diags(w)@mat).tocsc()).solve(F)[sl]*1000
        assert np.array_equal(direct([],[]),x['base'])
        largest=0.;pair={};ordered=groups[g]
        for j,q in enumerate(ordered):
            assert int(q['row'])==j and q['loads']=='C06|W+X' and q['unit']=='mm'
            z=np.random.default_rng([11,int(g),int(q['stream'])]).standard_normal((2,len(sl),2))
            if q['noise']=='clean':z.fill(0)
            else:assert not np.array_equal(z[0],z[1])
            assert hashlib.sha256(z.tobytes()).hexdigest()==q['innovation_id']
            s=v['sigma_mm'][j]
            base=x['base']+s*z[0]
            assert hashlib.sha256(base.tobytes()).hexdigest()==q['baseline_id']
            i=int(q['i']);d=float(q['d']);l=int(q['j']);d2=float(q['d2']);pre=q['support']
            assert pre==(('alt_' if q['pool']=='fit' else 'unseen_') if q['effect']=='support' else '')
            y=x[pre+'base'].copy()
            if i>=0:
                assert x['member_ids'][i]==q['member']
                if l>=0:
                    assert x['member_ids'][l]==q['member2'] and i!=l
                    if q['group'] not in pair:pair[q['group']]=direct([i,l],[d,d2])
                    y=pair[q['group']]
                else:y+=x[pre+'T'][i]*d/(1-x[pre+'rho'][i]*d)
            sign=int(q['load_or_drift_sign'])*np.array([1,-1])
            if q['effect']=='load':y*=1+.05*sign
            if q['effect']=='drift':y+=2*s*sign
            err=np.linalg.norm((y+s*z[1]-base)-v['delta_mm'][j],axis=0)
            assert np.all(err<=1.e-8+1.e-6*np.linalg.norm(y-x['base'],axis=0)),(g,j,err)
            largest=max(largest,max(err));total+=1
            if q['noise']!='clean':
                positive+=int(i>=0);negative+=int(i<0)
        out.append((g,len(ordered),len(pair),largest))
    assert total==6211 and positive+negative==6150 and sum(r[2] for r in out)==420
    save('matched.csv',['g','matched','unique_pairs','max_error_mm'],out)
    return dict(total=total,controls=total-positive-negative,damaged=positive,undamaged=negative,pairs=sum(r[2] for r in out),max_mm=max(r[3] for r in out))
rec=dict(ok=False,start=now(),command=[sys.executable,'-I','-B',*sys.argv],cpu=platform.processor(),python=sys.version)
try:
    import numpy as np,scipy,scipy.sparse as sp,threadpoolctl,psutil
    from scipy.sparse.linalg import splu
    def th():
        np.eye(2)@np.eye(2)
        v=threadpoolctl.threadpool_info()
        assert v and all(q['num_threads']==1 for q in v)
        return v
    rec.update(script=sha(Path(__file__)),scipy=scipy.__version__,numpy=np.__version__,before=th())
    info=main()
    rec.update(after=th(),ok=True,info=info);print(info)
except BaseException:
    rec.update(error=traceback.format_exc());raise
finally:
    rec.update(end=now(),seconds=time.perf_counter()-start,peak=psutil.Process().memory_info().peak_wset,events=len(events),blocked=sum(1-r[-1] for r in events))
    if not verify:
        n=datetime.datetime.now().strftime('%H%M%S_%f')
        save(n+'.csv','time event path write allowed'.split(),events.copy())
        output(n+'.json',json.dumps(rec,ensure_ascii=False,indent=2).encode())
    assert not rec['blocked']
