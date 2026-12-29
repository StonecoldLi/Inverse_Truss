"""Construction of all twenty directions from a common in-memory structural input.
Public query method can additionally request a spectral check, measured separately."""
from joint_cases import *
from timing import bench,info
from output_space import fit
from bounded import spectral_check
import statistics as st
from collections import defaultdict

def run(out,which,reps):
    assert_fresh(out)
    records=[];check=[];t=clock()
    net=weights('gnn',11)
    rng=np.random.default_rng(51277);cfg=jread(RES/'bounded/bounded.json')
    for g in which:
        x=bridge(g);F=x['F'];I=members(x,g)[0];S=stations(x,g,35,'Z')[:8]
        def full():
            sy=system(x)
            return JointResponse(x,(*sy,factor(sy[-1])),I,S,F,WEIGHT)
        def fit_new(label,step):return fit(x,I,S,F,WEIGHT,step,label,False,net,cfg)[0]
        op,_=prepare(x,cfg['cut'],False)
        calls={'direct':full,'network':lambda:fit_new('network',1),'warm2':lambda:fit_new('start',2),
               'trained1':lambda:fit_new('weights',1),'trained2':lambda:fit_new('weights',2),
               'fixed2':lambda:fit_new('standard',2),'block2':lambda:fit_new('block',2),
               'trained4':lambda:fit_new('weights',4),'spectral_only':lambda:spectral_check(op,cfg['cut'])}
        args=next(q for k,z,q in design(g,x) if k=='patch' and z=='G')
        bank=load(RES/'columns_cases/delta'/(g+'.npz'))
        # Order is four groups, each pure then M then G, each group 32.
        for label,fn in calls.items():
            if label=='spectral_only':
                assert fn()>0.
                continue
            key=label+('_11' if label in ('network','warm2') else '_0')
            a=fn().batch(*args)[1];target=bank[key][256:288]
            err=abs(a-target).max()
            assert err<1.e-11,(g,label,err)
            check.append(dict(g=g,arm=label,comparison=key,peak_m=err))
        bench(calls,info(g,'columns','setup',1,4,'vertical8'),rng,records,reps)
        table(out/'partial'/(g+'.csv'),[v for v in records if v['g']==g])
        print(g,round(clock()-t,1),flush=True)
    table(out/'raw.csv',records);table(out/'checks.csv',check)
    per=defaultdict(list)
    for v in records:per[v['g'],v['method']].append(v['ms'])
    group=[]
    samples=np.random.default_rng(82122).integers(0,len(which),(10000,len(which)))
    for method in calls:
        r=np.array([st.median(per[g,'direct']) for g in which])
        h=np.array([st.median(per[g,method]) for g in which])
        ratio=r/h;lo,hi=np.quantile(np.median(ratio[samples],axis=1),[.025,.975])
        group.append(dict(arm=method,n=len(r),median_ms=st.median(h),min_ms=min(h),max_ms=max(h),FE_to_method=st.median(ratio),
            ci_low=lo,ci_high=hi,method_faster=int(sum(r>h))))
    table(out/'summary.csv',group)
    provenance(out/'environment.json',[__file__,ENGINE/'joint_load.py',ENGINE/'output_space.py',Path(__file__).with_name('timing.py')])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--models',nargs='+');cli.add_argument('--reps',type=int,default=7)
    a=cli.parse_args()
    if a.reps<7 and not a.models:cli.error('At least seven trials required')
    run(a.out,a.models or base,a.reps)

