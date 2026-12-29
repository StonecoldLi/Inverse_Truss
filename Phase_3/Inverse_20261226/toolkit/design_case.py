"""Design a one-axis-per-station survey and independently test a new nominal input.
Single affected member, two named loads, matched healthy and current frames,
independent Gaussian errors, equal role probabilities, d uniform in 0.10 to 0.25.
No case reading, test load, archived truth or model catalogue is accessed.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='3'
from inverse import *
from cpu_trials import roster,sim,submit,issue,grade
from average_frames import write,average
from information_limit import calc
from types import SimpleNamespace
def streams(seed,role):
    def stream(k,*extra):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed),role,k,*extra])))
    return stream
def eligible(s,file):
    ids=s.free[s.free%3==2]//3
    allfree=set(s.free.tolist())
    base=[int(v) for v in ids if all(3*v+i in allfree for i in range(3))]
    if file:
        values=[int(v['node1'])-1 for v in csv_in(file)]
        check(len(values)==len(set(values)) and set(values)<=set(base),'available nodes must be unique, translations free')
        base=values
    check(len(base)>=3,'need at least three fully free stations')
    return np.searchsorted(s.free,(3*np.array(base)[:,None]+np.arange(3))).ravel()
def order(s,axes,names,sd,r,limit):
    labels,idx,count=np.unique(s.role,return_inverse=True,return_counts=True)
    remain=1./(3*count[idx])
    b=(.175/(1-.175*s.rho))**2*sum(s.N[z]**2 for z in names)/(2*(sd*1.e-6)**2)
    gain=-np.expm1(-np.square(s.V[axes])*(r/16*b))
    order=[];open_nodes=np.ones(len(axes)//3,dtype=bool)
    for j in range(limit):
        score=(gain@remain).reshape(-1,3)
        score[~open_nodes]=-np.inf
        v=int(np.argmax(score));open_nodes[v//3]=False
        remain*=1-gain[v]
        order.append(axes[v])
    return np.array(order)
def mask_rows(s,chosen,names,sd,r):
    return [dict(load=z,kind='node',id1=int(s.free[v]//3+1),axis='XYZ'[s.free[v]%3],
            unit='um',sd_frame=sd*math.sqrt(1./r),healthy='',current='',n_healthy=r,n_current=r)
            for z in names for v in chosen]
def arch_of(s,mask):
    return s.channels([dict(z,healthy=0.,current=0.) for z in mask])[0]
def design(s,avail,names,a,dest):
    gen=streams(a.seed,1)
    st,t,d=roster(s.role,(a.pilot,0,a.pilot),gen)
    n=len(avail)//3
    pp=sorted(set(max(3,(v*n+99)//100) for v in (5,10,15,20,25,30,35,40,50,60,70,85,100)))
    attempts=[];ok=[]
    for r in sorted(set(a.repeats)):
        if ok and 4*pp[0]*r>min(v['raw'] for v in ok):break
        allowed=[p for p in pp if a.max_readings is None or 4*p*r<=a.max_readings]
        if not allowed:break
        seq=order(s,avail,names,a.sd,r,allowed[-1])
        def test(p):
            rows=mask_rows(s,seq[:p],names,a.sd,r)
            arch=arch_of(s,rows)
            scores=submit(arch,sim(arch,t,d,gen(36),len(s.free),seq[:p]))
            cuts,alarm,heads,_,_,sha=issue(scores,st==0)
            hits=int(np.sum((st==2)&alarm&(heads==t[:,None]+1).any(1)))
            record=dict(stations=p,repeats=r,raw=4*p*r,hits=hits,n=a.pilot,rate=hits/a.pilot,
                        passed=int(hits/a.pilot>=.84),alarm=float(cuts[0]),digest=sha)
            attempts.append(record)
            if record['passed']:ok.append(record)
            print('pilot',p,r,hits,'of',a.pilot,flush=True)
            return record['passed']
        i=-1;j=len(allowed)-1
        if not test(allowed[j]):continue
        while j-i>1:
            mid=(i+j)//2
            if test(allowed[mid]):j=mid
            else:i=mid
    check(attempts,'budget cannot afford the smallest tested configuration')
    write(attempts,dest/'pilot.csv')
    best=min(ok,key=lambda q:(q['raw'],q['repeats'],-q['hits'])) if ok else min(attempts,key=lambda q:(-q['hits'],q['raw'],q['repeats']))
    return best
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('--loads',nargs=2,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--available',type=Path,help='optional CSV with node1 in preference order')
    p.add_argument('--sd',type=float,default=1.25,help='single independent frame, micrometres')
    p.add_argument('--seed',type=int,default=70031)
    p.add_argument('--repeats',nargs='+',type=int,default=[1,2,3,4,6,8])
    p.add_argument('--max-readings',type=int,help='optional total scalar budget for two loads and both states')
    p.add_argument('--pilot',type=int,default=4000,help='per state, design only')
    p.add_argument('--cal',type=int,default=40000,help='healthy calibration')
    p.add_argument('--test',type=int,default=30000,help='independent confirmation per state')
    p.add_argument('--family-size',type=int,default=1,help='number of designs making simultaneous claims')
    a=p.parse_args()
    x=read(a.model);s=Structure(x)
    check(a.seed>=0 and min(a.pilot,a.cal)>=200 and min(a.test,a.family_size,min(a.repeats))>=1,'invalid settings')
    check(len(set(a.loads))==2 and set(a.loads)<=set(s.F),'two distinct identification loads required')
    check(np.isfinite(a.sd) and a.sd>0,'positive standard deviation')
    avail=eligible(s,a.available)
    a.dest.mkdir(parents=True,exist_ok=False)
    save(a.dest/'settings.json',dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},eligible=len(avail)//3,
           available_nodes1=(s.free[avail[::3]]//3+1).tolist(),independence=True,phase='simulation only'))
    best=design(s,avail,a.loads,a,a.dest)
    r=best['repeats'];pt=best['stations']
    chosen=order(s,avail,a.loads,a.sd,r,pt)
    rows=mask_rows(s,chosen,a.loads,a.sd,r)
    sig=fingerprint(x,rows)
    record=dict(fingerprint=sig,loads=a.loads,**best)
    save(a.dest/'selected.json',record)
    arch=arch_of(s,rows)
    upper=calc(arch.s,s.rho,np.exp(arch.log_prior))
    # Independent samples, retaining every damaged and intact test.
    gen=streams(a.seed,2)
    st,t,d=roster(s.role,(a.cal,a.test,a.test),gen)
    preds=submit(arch,sim(arch,t,d,gen(36),pt,np.arange(pt)))
    action=issue(preds,st==0)
    check(sig==read(a.dest/'selected.json')['fingerprint'],'selection changed')
    save(a.dest/'receipt.json',dict(fingerprint=sig,actions=action[-1],n=len(st)))
    stats=grade(action,st,t,.05/(4*a.family_size))
    result=dict(**stats,pilot_target_met=bool(best['passed']),upper=upper,readings=reading_count(rows),
        conclusion='supported for this simulation' if stats['joint'] else 'joint targets not established',
        scope='one fixed nominal model and error law; no field validation or global minimum claim')
    save(a.dest/'confirmation.json',result)
    c=a.dest/'case';c.mkdir()
    save(c/'model.json',x)
    save(c/'calibration.json',dict(fingerprint=sig,alarm=stats['threshold'],strict=stats['write_threshold'],
         n=a.cal,scope='single nominal model, simulated independent frames, check confirmation.json before use'))
    if r>1:
        raw=[dict(**{k:q[k] for k in ('load','kind','id1','axis','unit')},sd_frame=a.sd,
            state=state,rep=i+1,value='') for q in rows for state in ('healthy','current') for i in range(r)]
        check(fingerprint(x,average([dict(q,value=0.) for q in raw]))==sig,'raw signature')
        write(raw,c/'raw.csv')
    else:write(rows,c/'readings.csv')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()

