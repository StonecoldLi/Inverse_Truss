"""Check already defined D and G candidates against fixed binary coefficients.
The audit is deliberately separate from the production forward solve."""
from bridge import *
from bounded import prepare,graph_states
from enclosure import Enclosure,Q,upper,lower,compare_ball
from refine import IterativeAccuracy
import csv
def grade(low,high,t):
    if high is not None and high<=t:return 1
    if low is not None and low>t:return -1
    return 0
def single(g,folder,cache):
    folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/(g+'.csv')).exists()
    start=clock()
    x=bridge(g,True);F,keys,gamma=loading(x,g);I0=idxset(x,g);S=stations(x,g)
    keys=list(keys);W=WEIGHT if gamma.any() else None
    ic=Influence(x,F,I0,weight=W)
    sy=ic.B,ic.Bc,ic.k,ic.K
    corr=IterativeAccuracy(ic)
    cfg=jread(RES/'bounded/bounded.json')
    op,_=prepare(x,cfg['cut'],True,sy)
    it=graph_states(op,F,I0,cfg['weights'],(4,5),W);step,net=next(it);assert step==4
    before=clock()
    check=Enclosure(ic)
    after=clock()
    head=dict(**context(g),**check.diagnostics(),prepare_s=after-before)
    print(g,'directions',check.n,'defect',head['inverse_defect_inf'],'setup',round(after-before,2),flush=True)
    records=[];cur=0;test_time=0.
    row0=read(RES/'refined/models'/(g+'.csv'))
    for shp,slot,I,w in patterns(x,g):
        for level in LEVELS:
            tag=metadata(x,g,shp,slot,I,w,level);d=level*w
            df=np.outer(gamma,source(x,I,d))
            a=ic.delta(I,d,gamma)
            ref=corr.delta(I,d,gamma,a,df)[0]
            g4=net.delta(I,d,gamma)
            truth=refactor_change(x,F,*sy[:3],ic.Y,I,d,df)[0]
            test_start=clock()
            pred={'update':a,'refined':ref,'graph4':g4}
            ag=[norm(q-r,axis=1) for q,r in zip(g4,truth)]
            for j,(C,rd) in enumerate(check.evaluate(I,d,df,a[0])):
                old=row0[cur];last=cache[cur];cur+=1
                for prior in [old,last]:
                    assert (int(prior['slot']),float(prior['level']),prior['key'],prior['members'])==(slot,level,keys[j],tag['members'])
                record=dict(**tag,key=keys[j],rD_N=upper(rd),r0_N=upper(check.res0[j]))
                for i,k in enumerate('uNR'):
                    p={name:val[i][j] for name,val in pred.items()}
                    record[k+'_active']=int(old[k+'_active'])
                    record[k+'_active_G']=int(last[k+'_active'])
                    record[k+'_original_norm']=float(old[k+'_norm'])
                    record[k+'_d_match']=int(norm(a[i][j]-ref[i][j])==float(old[k+'_update_abs']) and
                                                norm(ref[i][j])==float(old[k+'_norm']))
                    record[k+'_g_match']=int(ag[i][j]==float(last[k+'_abs']))
                    (lo,hi),bounds=compare_ball(*C[i],p)
                    record[k+'_size_min']=lower(lo);record[k+'_size_max']=upper(hi)
                    record[k+'_radius']=upper(C[i][2])
                    for name,(a1,b1,r1,s1) in bounds.items():
                        z=k+'_'+name
                        record[z+'_abs_min']=lower(a1);record[z+'_abs_max']=upper(b1)
                        record[z+'_min']=lower(r1) if r1 is not None else ''
                        record[z+'_max']=upper(s1) if s1 is not None else ''
                        record[z+'_pct2']=grade(r1,s1,Q(1,50))
                        record[z+'_tight']=grade(r1,s1,Q(1,10**7))
                        if name=='graph4':
                            record[k+'_G_bound']=grade(a1,b1,Q(float(last[k+'_cap'])))
                records.append(record)
            test_time+=clock()-test_start
    assert cur==len(row0)==len(cache)
    elapsed=clock()-start
    head.update(checked_s=test_time,overall_s=elapsed)
    table(folder/(g+'.csv'),records);dump(folder/(g+'.json'),head)
    print(g,'complete',cur,round(elapsed,2),flush=True)
def audit(out,models):
    d=out/'models';d.mkdir(parents=True,exist_ok=True)
    cache={k:[] for k in models}
    with (RES/'confirm/states.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['g'] in cache:
                cache[row['g']].append({k:v for k,v in row.items() if k in ('slot','level','key','members') or
                                         k.endswith(('_active','_cap','_abs'))})
    for g in models:single(g,d,cache[g])
def collect(out):
    head=[jread(out/'models'/(g+'.json')) for g in BR]
    table(out/'models.csv',head)
    provenance(out/'environment.json',[__file__,ENGINE/'enclosure.py',ENGINE/'refine.py',ENGINE/'reanalysis.py',RES/'bounded/bounded.json'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--models',nargs='+')
    cli.add_argument('--collect',action='store_true')
    a=cli.parse_args()
    if not a.collect:audit(a.out,a.models or list(BR))
    if a.collect or not a.models:collect(a.out)

