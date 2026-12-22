"""K4a. Post-hoc numerical checks in the transformed static coefficient, then separate counting."""
import os,sys,csv,io,hashlib,json,time,datetime,traceback
from collections import defaultdict,Counter
from pathlib import Path
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np,psutil,threadpoolctl
if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode):raise RuntimeError('Use python -I -B verify.py mass|count')
D=Path(__file__).resolve().parent
T=D.parents[1]
R='revision/intervals/'
A='action/run01/'
os.chdir(D)
mode=sys.argv[1]
assert mode in ('mass','count')
graphs=list(map(str,range(25,55)))
targets=('geo10','geo100','fix01','strain','joint')
files=([A+'revealed.csv',A+'predictions.csv']+[f'{a}/{g}.{e}' for a,e in [('cache','npz'),('modal/data','npz'),('pred','csv'),('dyn','csv')] for g in graphs] if mode=='mass'
       else ['cases.csv',A+'cases.csv',R+'paired.csv',R+'coverage.csv',R+'changes.csv'])
files+=[R+'interval_sets.csv']
allow={T/p for p in files+['manifest.csv','revision/index.csv']}
events=Counter();outputs={};inputs={}
def guard(ev,args):
    if ev!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    write=bool(args[2]&(os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
    if T.parents[2] not in p.parents and not write:return
    ok=D in p.parents or (not write and p in allow)
    events[os.path.relpath(p,D),int(write),int(ok)]+=1
    if not ok:raise PermissionError(p)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,b):
    p=Path(p)
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
    outputs[p.as_posix()]=sha(p)
def table(name,rs,head=None):
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=head or list(rs[0]),lineterminator='\n')
    w.writeheader();w.writerows(rs);put(name,s.getvalue().encode('utf-8-sig'))
def dump(p,r):put(p,json.dumps(r,indent=2,allow_nan=False).encode('utf8'))
def check():
    lookup={}
    for p,h in [('manifest.csv','ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf'),('revision/index.csv','170d5d6528889dc01beb97a32295b04565325e436ca98361e4c5dfb9d6f02f09')]:
        assert sha(T/p)==h
        inputs[p]=h
        lookup.update((r['file'],r) for r in rows(T/p))
    for p in files:
        q=T/p;r=lookup[p]
        assert q.stat().st_size==int(r['bytes']) and sha(q)==r['sha256'],p
        inputs[p]=r['sha256']
    for p in ['verify.py','plan.md']:inputs['local/'+p]=sha(p)
    if mode=='count':
        v=json.loads(Path('mass.json').read_text('utf8'))
        assert v['code']==sha('verify.py') and v['file']==sha('mass.csv') and v['frozen']==sha(T/(R+'interval_sets.csv'))
        inputs['local/mass.csv']=v['file'];inputs['local/mass.json']=sha('mass.json')
def key(r):
    return (r['g'],r['row'],r.get('arm') or r.get('condition') or ('base' if r['permission']=='base' else r['permission']+'_'+r['strategy']))
def load(p,names):
    with np.load(p,allow_pickle=False) as z:return {name:z[name] for name in names.split()}
def coeffs(frozen):
    # Independently assemble the quadratic with 2x2 inverse covariance instead of sequential whitening.
    extra={key(r):r for r in rows(T/(A+'revealed.csv'))}
    old={key(r):r for r in rows(T/(A+'predictions.csv'))}
    assert len(extra)==10800 and len(old)==12000
    for g in graphs:
        for part in ('pred','dyn'):
            old.update((key(q),q) for q in rows(T/f'{part}/{g}.csv') if q['method']=='A0' and q['condition'] in targets)
    assert set(old)==set(frozen) and len(old)==18000
    res=[]
    for g in graphs:
        x=load(T/f'cache/{g}.npz','ids nodes p T rho row delta sigma strain E fix01 fix01_sd')
        M=load(T/f'modal/data/{g}.npz','row freq_y freq_T shape_y shape_T valid')
        p=int(x['p']);idmap={v:i for i,v in enumerate(x['ids'])}
        for k,r in frozen.items():
            if k[0]!=g:continue
            _,j,arm=k
            assert all(old[k][q]==r[q] for q in ('first','lo','hi','rate')) and r['first'] and r['components']=='1',k
            i=int(np.flatnonzero(x['row']==int(j))[0]);m=idmap[r['first']];h=x['rho'][m]
            n=len(x['nodes']) if arm=='geo100' else p
            w=x['T'][m,:n]
            y=x['fix01' if arm=='fix01' else 'delta'][i,:n]
            s=x['fix01_sd' if arm=='fix01' else 'sigma']
            a=np.sum(w*w/(2*s*s));b=np.sum(w*y/(2*s*s));u=v=0
            if arm=='joint':
                l=int(np.flatnonzero(M['row']==int(j))[0])
                mask=M['valid'][l]
                for part in ('freq','shape'):
                    t=M[part+'_T'][m].reshape(6,-1)[mask]
                    obs=M[part+'_y'][l].reshape(6,-1)[mask]
                    u+=np.sum(t*t);v+=np.sum(t*obs)
            elif arm=='strain':
                e=x['E'][m];a+=np.sum(e*e)/50;b+=np.sum(e*x['strain'][i])/50
            elif arm not in targets and arm!='base':
                extra_obs=extra[k]
                if int(extra_obs['trigger']):
                    pos=int(extra_obs['index']);assert x['nodes'][pos]==extra_obs['node']
                    measured=float(extra_obs['extra_delta']);t=x['T'][m,pos,0]
                    if int(extra_obs['shared']):
                        # Remove the original term then use [1,1] @ inv([[2,1],[1,2]]) = [1,1]/3.
                        assert pos<p and w[pos,0]==t
                        a+=2*t*t/(3*s[0]**2)-t*t/(2*s[0]**2)
                        b+=t*(y[pos,0]+measured)/(3*s[0]**2)-t*y[pos,0]/(2*s[0]**2)
                    else:
                        a+=t*t/(2*s[0]**2);b+=t*measured/(2*s[0]**2)
                else:assert not extra_obs['extra_delta']
            l0,r0=json.loads(r['sets'])[0]
            assert 0<=l0<r0<=.8 and (r0==.8)==int(r['endpoint_hi']) and (l0==0)==int(r['endpoint_lo'])
            assert abs((r0-l0)-float(r['width']))<1e-14
            res.append((k,(a,b,h,u,v,float(r['rate']),float(r['lo']),float(r['hi']),l0,r0,float(r['level']),float(old[k]['score']))))
    return res
def integrate(mat,step):
    # d=c/(1+hc). Tanh-sinh on each finite c segment. Uniform prior in d, no density truncation.
    a,b,h,u,v,rate,lo,hi,l,r,level,score=mat.T[:,:,None]
    C=lambda d:d/(1-h*d)
    assert np.all((lo>0)&(lo<hi)&(hi<.8)&(rate>=0)&(rate<=.8+1e-14))
    c0=C(rate)
    peak=c0*(b-.5*a*c0)+rate*(v-.5*u*rate)
    err=np.abs(peak*2-score)/np.maximum(1,score)
    assert err.max()<1e-7
    points=np.sort(C(np.hstack([lo*0,lo,hi,l,r,np.minimum(rate,.8),hi*0+.8])),axis=1)
    left=points[:,:-1];right=points[:,1:]
    t=np.arange(-round(3.2/step),round(3.2/step)+1)*step
    x=np.pi*.5*np.sinh(t)
    weights=step*np.pi*.25*np.cosh(t)/np.cosh(x)**2
    cc=left[:,:,None]+(right-left)[:,:,None]*(.5+.5*np.tanh(x))
    cc=cc.reshape(len(mat),-1)
    dd=cc/(1+h*cc)
    val=(cc-c0)*(b-.5*a*(cc+c0))+(dd-rate)*(v-.5*u*(dd+rate))
    assert val.max()<1e-6
    # On all nodes verify selected points have at least the level density, in d units.
    gap=np.maximum(np.where((cc>=C(l))&(cc<=C(r)),-level-val,val+level),0).max(axis=1)
    g=(np.exp(val)/(1+h*cc)**2).reshape(len(mat),6,-1)
    wt=(right-left)*(g@weights)
    norm=wt.sum(1)
    assert norm.min()>0
    prob=lambda use:(wt*use).sum(1)/norm
    end=lambda d:np.abs((C(d)-c0)*(b-.5*a*(C(d)+c0))+(d-rate)*(v-.5*u*(d+rate))+level)
    return np.column_stack([norm,prob((left>=C(l))&(right<=C(r))),prob(right<=C(lo)),prob(left>=C(hi)),
                            np.maximum(end(l)*(l>0),end(r)*(r<.8)),gap,err])
def mass():
    frozen={key(q):q for q in rows(T/(R+'interval_sets.csv'))}
    raw=coeffs(frozen);assert len(raw)==18000
    out=[];errkeys=[]
    for i in range(0,len(raw),100):
        a=np.array([t for k,t in raw[i:i+100]])
        rough=integrate(a,.04);fine=integrate(a,.02)
        for (k,_),first,z in zip(raw[i:i+100],rough,fine):
            record=dict(g=k[0],row=k[1],arm=k[2],mass=z[1],mass_error=abs(z[1]-.95),tail_error=max(abs(z[2]-.025),abs(z[3]-.025)),density_level_error=z[4],
                        membership_error=z[5],score_rel_error=z[6],step_error=max(abs(first[0]/z[0]-1),*abs(first[1:4]-z[1:4])))
            out.append(record)
            for field,val in record.items():
                if field.endswith('error') and not (0<=val<1e-6):errkeys.append(dict(g=k[0],row=k[1],arm=k[2],metric=field,error=val))
    table('mass_fine_failures.csv',errkeys,'g row arm metric error'.split())
    assert not errkeys,errkeys[:3]
    table('mass.csv',out)
    info=dict(n=len(out),code=sha('verify.py'),frozen=sha(T/(R+'interval_sets.csv')),file=sha('mass.csv'),
              maxima={q:max(r[q] for r in out) for q in out[0] if q.endswith('error')})
    dump('mass.json',info);return info

def main():
    Path('logs').mkdir(exist_ok=True)
    base='logs/'+mode+datetime.datetime.now().strftime('_%Y%m%d_%H%M%S_%f')
    tic=time.perf_counter()
    receipt=dict(start=now(),python=sys.version,numpy=np.__version__,cpu=os.environ.get('PROCESSOR_IDENTIFIER'),
                 command=[sys.executable,'-I','-B',*sys.argv],inputs=inputs,before=threadpoolctl.threadpool_info(),ok=False)
    sys.addaudithook(guard)
    try:
        check()
        if mode=='count':
            inputs['local/count.py']=sha('count.py')
            exec(compile(Path('count.py').read_bytes(),'count.py','exec'),globals())
        receipt['summary']=mass() if mode=='mass' else count()
        receipt['after']=threadpoolctl.threadpool_info()
        assert all(i['num_threads']==1 for i in receipt['before']+receipt['after'])
        receipt['ok']=True
        print(receipt['summary'])
    except BaseException:
        receipt['error']=traceback.format_exc();raise
    finally:
        table(base+'.csv',[dict(file=p,write=w,allowed=a,opens=n) for (p,w,a),n in sorted(events.items())])
        receipt.update(outputs=dict(outputs),end=now(),seconds=time.perf_counter()-tic,peak=psutil.Process().memory_info().peak_wset,
                       blocked=sum(n for (p,w,a),n in events.items() if not a))
        dump(base+'.json',receipt)
        print(base)
if __name__=='__main__':main()
