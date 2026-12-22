"""Post-score audit. Replays choices and archived observations without refitting any rule."""
from pathlib import Path
import os,sys,json,csv,time,datetime,hashlib,traceback,platform,re
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[env]='1'
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
D=Path(__file__).resolve().parent
P=D.parent
assert re.fullmatch('run[0-9]{2,}',sys.argv[1]) and re.fullmatch('audit[0-9]{2,}',sys.argv[2])
source=D/sys.argv[1];dest=D/sys.argv[2];dest.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_text(encoding='utf8'))
def stamp():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def text(rows):
    import io
    buf=io.StringIO()
    o=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    o.writeheader();o.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')
events=[]
def hook(etype,argv):
    if etype!='open' or not isinstance(argv[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(argv[0])))
    write=bool(argv[2] & (os.O_TRUNC|os.O_RDWR|os.O_APPEND|os.O_WRONLY|os.O_CREAT))
    if P.parents[2] not in p.parents and not write:return
    ok=p.parent==dest or (not write and (p.parent==source or p==D/'diagnostic.py' or (p.parent==P/'cache' and re.fullmatch('[0-9]{2}.npz',p.name))))
    events.append(dict(time=stamp(),file=str(p.relative_to(P)),write=int(write),ok=int(bool(ok))))
    if not ok:raise PermissionError(p)
def save(k,data):
    p=dest/k
    with p.open('xb') as f:f.write(data)
    receipt['outputs'][k]=sha(p)
def write(k,frame):save(k+'.csv',frame.to_csv(index=False,float_format='%.17g',line_terminator='\n').encode('utf-8-sig'))
def read(k):
    return pd.read_csv(source/(k+'.csv'),low_memory=False,dtype={k:str for k in ('g','node','member','member2','top','first','amplitudes')},float_precision='round_trip')
def main():
    verify=obj(source/'verify.json')
    assert verify['ok'] and verify['blocked']==0
    logs=[]
    for stage in ['prepare','choose','reveal','submit','score','verify']:
        p=source/(stage+'.json');r=obj(p)
        receipt['inputs'][str(p.relative_to(P))]=sha(p)
        assert r['ok'] and r['blocked']==0 and r['source']==verify['source']
        assert stage=='verify' or sha(p)==verify['previous'][p.name]
        assert sha(source/(stage+'_events.csv'))==r['log_sha']
        for k,v in r['outputs'].items():assert sha(source/k)==v
        logs.append(dict(stage=stage,seconds=r['seconds'],peak_bytes=r['peak_bytes'],events=r['events'],blocked=r['blocked']))
    save('process.csv',text(logs))
    d=read('cases')
    data=read('revealed');initial=read('initial')
    assert len(d)==12000 and len(data)==10800 and len(initial)==1200
    raw=initial.sort_values(['g','row'])
    assert np.array_equal(np.random.default_rng(4042026).random(len(raw)),raw.u)
    u={(r.g,r.row):r.u for r in raw.itertuples()}
    orig={(r.g,r.row):r for r in d[d.arm=='base'].itertuples()}
    starts=read('starts')
    assert len(starts)==1200
    choices=0;comp=0;probes=[];archive=[]
    quadrature_nodes,quad_w=np.polynomial.legendre.leggauss(80)
    # Reintegrate 270 spot checks independently over d rather than the fitted coefficient.
    inputs=read('spot').sort_values(['g','row'])
    for g,block in data.groupby('g'):
        p=P/'cache'/(g+'.npz')
        assert sha(p)==verify['inputs'][str(p.relative_to(P).as_posix())]
        receipt['inputs'][str(p.relative_to(P))]=verify['inputs'][str(p.relative_to(P).as_posix())]
        with np.load(p,allow_pickle=False) as f:
            names=f['ids'];T=f['T'];rho=f['rho'];sigma=f['sigma'];nodes=f['nodes'];pos={int(k):i for i,k in enumerate(f['row'])}
            pre=int(f['p']);n=len(nodes);q=(n+4)//5
            delta=f['delta'];rep=f['repeat'];ind=f['repeat_ind']
        refs={k:i for i,k in enumerate(names)}
        for per,allowance in [('base',pre),('independent',n+pre),('shared',n),('restricted',q)]:
            archive.append(dict(g=g,permission=per,n=n,p=pre,q=q,C06_archive=allowance,WX_archive=pre,total=allowance+pre,
                        locations=min(allowance,n),frames=2+int(per=='independent'),loads=2,switches=1,
                        active_pool=0 if per=='base' else min(allowance,n)-pre,repeat_pool=0 if per=='base' else pre))
        spot={(a.row,a.permission,a.strategy) for a in inputs[inputs.g==g].itertuples()}
        for r in block.itertuples():
            ref=orig[g,r.row];i=pos[r.row]
            if not r.trigger:
                assert r.index==-1 and pd.isna(r.extra_delta)
                continue
            choices+=1
            repeat=r.strategy=='repeat'
            lo=0 if repeat else pre
            hi=pre if repeat else (q if r.permission=='restricted' else n)
            assert r.pool==hi-lo and lo<=r.index<hi and nodes[r.index]==r.node
            if r.strategy=='random':
                idx=lo+int(u[g,r.row]*(hi-lo))
            else:
                values=[np.zeros(hi-lo)]
                if pd.notna(ref.top):
                    for m,h in zip(ref.top.split('|'),ref.amplitudes.split('|')):
                        j=refs[m];amp=float(h)
                        values.append(T[j,lo:hi,0]*amp/(1-rho[j]*amp))
                distance=np.ptp(np.stack(values),axis=0)/(np.sqrt(6 if r.shared else 2)*sigma[0])
                idx=lo+int(np.argmax(distance))
                assert np.isclose(distance[r.index-lo],r.z_span,rtol=1.e-11,atol=1.e-11)
            assert idx==r.index,(g,r.row,r.permission,r.strategy,idx,r.index)
            if repeat:z=(rep if r.shared else ind)[i,idx]
            else:z=delta[i,idx,0]
            assert z==r.extra_delta
            comp+=1
            if (r.row,r.permission,r.strategy) not in spot:continue
            # Build a separate design matrix and whiten its shared pair using the symmetric inverse square root.
            mat=(T[:,:pre,:]/(np.sqrt(2)*sigma)).reshape(len(rho),-1)
            y=(delta[i,:pre]/(np.sqrt(2)*sigma)).ravel()
            obs=np.column_stack((mat,T[:,idx,0]/(np.sqrt(2)*sigma[0])))
            yy=np.r_[y,z/(np.sqrt(2)*sigma[0])]
            if r.shared:
                cov=np.array([[1.,.5],[.5,1.]])
                eig,V=np.linalg.eigh(cov);M=(V*eig**-.5)@V.T
                obs[:,[idx*2,-1]]=obs[:,[idx*2,-1]]@M
                yy[[idx*2,-1]]=yy[[idx*2,-1]]@M
            a=np.einsum('ij,ij->i',obs,obs);b=obs@yy
            cap=.8/(1-.8*rho);c=np.clip(np.divide(b,a,out=np.zeros_like(a),where=a>0),0,cap)
            peak=(b-.5*a*c)*c
            s=np.abs(b-a*c)
            rad=120/np.maximum(np.sqrt(s*s+120*a)+s,1e-100)
            def rate(cc):return cc/(1+rho*cc)
            L=rate(np.maximum(0,c-rad));U=rate(np.minimum(cap,c+rad));center=rate(c)
            def part(l,h):
                mid=.5*(l+h);half=.5*(h-l)
                x=mid[:,None]+half[:,None]*quadrature_nodes
                k=x/(1-rho[:,None]*x)
                return half*(np.exp(k*(b[:,None]-.5*a[:,None]*k)-peak[:,None])@quad_w)
            value=part(L,center)+part(center,U)
            prob=expit(logsumexp(peak+np.log(value/.8))-np.log(len(rho)))
            sub=d[(d.g==g)&(d.row==r.row)&(d.permission==r.permission)&(d.strategy==r.strategy)].iloc[0]
            err=abs(prob-sub.prob)
            cdf_errors=[]
            if pd.notna(sub['first']):
                j=refs[sub['first']]
                for point,target in [(sub.lo,.025),(sub.hi,.975)]:
                    mid=.5*(L[j]+point);half=.5*(point-L[j])
                    x=mid+half*quadrature_nodes
                    k=x/(1-rho[j]*x)
                    mass=half*(np.exp(k*(b[j]-.5*a[j]*k)-peak[j])@quad_w)/value[j]
                    cdf_errors.append(abs(mass-target))
            e=max([0]+cdf_errors)
            assert max(err,e)<1.e-7,(g,r.row,r.permission,r.strategy,err,e)
            probes.append(dict(g=g,row=r.row,permission=r.permission,strategy=r.strategy,prob_error=err,
                               interval_checked=len(cdf_errors),interval_cdf_error=e))
    assert choices==comp==8739 and len(probes)==270
    save('posterior_check.csv',text(probes))
    save('archive.csv',text(archive))
    q=d[d.read_add==1].copy()
    group=['g','row','node','shared']
    nreal=q.groupby(group).size()
    assert (q.groupby(group)[['score','top','amplitudes','prob']].nunique(dropna=False)==1).all().all()
    flips=q[q.groupby(group).alarm.transform('nunique')>1]
    write('same_input_flips',flips[['g','row','node','arm','scope','member','score','cut','top','alarm','top_hit']])
    d=d.merge(d[d.arm=='base'][['g','row','score','cut','top','raw_top','alarm','top_hit']],on=['g','row'],suffixes=('','_old'),validate='many_to_one')
    diff=d[(d.top_hit!=d.top_hit_old)&(d.scope=='primary')]
    write('primary_net_keys',diff[['g','row','arm','member','d','node','score_old','score','cut_old','cut','top_old','top','raw_top_old','raw_top','alarm_old','alarm','top_hit_old','top_hit']])
    assert (d[d.trigger==0].alarm==d[d.trigger==0].alarm_old).all()
    assert d[d.read_add==0].top.fillna('').equals(d[d.read_add==0].top_old.fillna(''))
    # Recompute key contrasts using case-level weighting with all graph multiplicities.
    contrasts=[]
    for scope in ['primary','strong','pair','healthy']:
        w=d[d.scope==scope]
        metric='alarm' if scope=='healthy' else 'top_hit'
        arrays=w.groupby(['g','arm'])[metric].mean().unstack()
        for name in arrays.columns:
            if name=='base':continue
            for field in ['scale','family','design','floor']:
                for subgroup,df in w.groupby(field):
                    idx=sorted(df.g.unique());n=len(idx)
                    if n<=2:continue
                    vals=(arrays[name]-arrays.base).loc[idx].values*100.
                    mat=np.random.default_rng(11).integers(0,n,(2000,n))
                    lo,hi=np.quantile(vals[mat].mean(axis=1),[.025,.975])
                    contrasts.append(dict(scope=scope,metric=metric,axis=field,level=subgroup,arm=name,reference='base',graphs=n,
                                  n=len(df[df.arm==name]),diff_pp=vals.mean(),lo=lo,hi=hi))
    save('stratum_differences.csv',text(contrasts))
    return dict(policy_checks=choices,measurements=comp,posterior_cases=len(probes),max_probability_diff=float(max(r['prob_error'] for r in probes)),
                max_interval_cdf_error=float(max(r['interval_cdf_error'] for r in probes)),
                repeated_sets=int((nreal>1).sum()),changed_alarm_sets=flips.groupby(group).ngroups,
                changed_effective_sets=int((q.groupby(group).top_hit.nunique()>1).sum()),same_input_untriggered_alarm_flips=0)
start=time.perf_counter()
receipt=dict(start=stamp(),command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,cpu=platform.processor(),
             inputs={'diagnostic.py':sha(D/'diagnostic.py')},outputs={},ok=False)
sys.addaudithook(hook)
try:
    import numpy as np,pandas as pd,scipy,psutil,threadpoolctl
    from scipy.special import expit,logsumexp
    receipt['checks']=main()
    receipt.update(packages=[np.__version__,pd.__version__,scipy.__version__],threads=threadpoolctl.threadpool_info(),
                   peak=psutil.Process().memory_info().peak_wset)
    assert all(x['num_threads']==1 for x in receipt['threads'])
    receipt['ok']=True
    print(receipt['checks'])
except BaseException:
    receipt['failure']=traceback.format_exc()
    raise
finally:
    receipt.update(seconds=time.perf_counter()-start,end=stamp(),events=len(events),blocked=sum(not e['ok'] for e in events))
    save('events.csv',text(events))
    (dest/'receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
