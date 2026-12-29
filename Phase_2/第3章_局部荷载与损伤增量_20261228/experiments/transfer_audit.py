"""Offline, independent absolute/relative/derivative checks. Retain all cases."""
from joint_cases import *
from transfer_certificate import TransferAudit,Q,upper
from collections import Counter
KEEP=['direct_0','trained1_0','trained2_0','trained4_0','fixed2_0','warm2_29']
def runone(g,out,net):
    x=bridge(g);F=x['F'];I=members(x,g)[0];S=stations(x,g,35,'Z')[:8]
    designs=list(design(g,x))
    begin=clock();check=TransferAudit(x,I,S,F,WEIGHT)
    ready=clock()
    print(g,'setup',round(ready-begin,2),flush=True)
    bounds=[]
    for kind,mode,q in designs:
        nodes,f,idx,d,c,w=q
        for j in range(len(nodes)):
            q1=check.evaluate(nodes[j],f[j],idx[j],d[j],None if c is None else c[j],None if w is None else w[j])
            bounds.append(q1)
    computed=clock()
    def width(p):return upper(Q(p.rad,1<<p.bits))
    _,sy=exact(x,F,True)
    ref={}
    for sub in ('joint_cases','columns_cases'):
        for r in read(RES/sub/'scores'/(g+'.csv')):
            label=r['arm']+'_'+r['seed']
            if label in KEEP and ((label=='direct_0')==(sub=='joint_cases')):
                ref[label,r['kind'],r['mode'],int(r['row'])]=r
    assert len(bounds)==384 and len(ref)==len(KEEP)*384
    original=load(RES/'columns_cases/delta'/(g+'.npz'))
    def compare_arm(label,col):
        lib=JointResponse(x,sy if col is None else (*sy[:4],None),I,S,F,WEIGHT,columns=col)
        rows=[];h=0;peak=0.;archive=original[label]
        for kind,mode,args in designs:
            y=lib.batch(*args,jacobian=True)
            for j in range(len(y[0])):
                u,v,w,J=bounds[h]
                y0,dy,y1,jac=[v0[j] for v0 in y]
                peak=max(peak,abs(dy-archive[h]).max())
                a=u.compare(y0);b=v.compare(archive[h]);c=w.compare(y1)
                d=[r.compare(t,step=10000) for r,t in zip(J,jac.T)]
                sig=v.strong(u)
                ji=[r.strong(u,10000) for r in J]
                live=[t for t,s in zip(d,ji) if s>0]
                scores=[z[1] for z in live]
                prior=ref[label,kind,mode,j+1]
                flags=[(a[0],float(prior['initial_error_um'])<=.01),
                        (b[0],int(prior['accept_abs'])),(b[1],int(prior['accept_rel'] or -1)),
                        (c[0],float(prior['total_error_um'])<=.01)]
                mismatch=sum(int(bool(result) and int(result>0)!=prev) for result,prev in flags)
                mismatch+=int(sig!=1 or len(live)!=int(prior['Jac_active']) or scores.count(1)!=int(prior['Jac_pass']))
                mismatch+=int(int(all(z[0]==1 for z in d))!=int(prior['Jac_accept_abs']))
                maxlin=max(z[2] for z in d)
                rows.append(dict(arm=label,kind=kind,mode=mode,row=j+1,
                    before=a[0],delta=b[0],after=c[0],active=sig,rel=b[1],Jactive=len(live),
                    Jpass=scores.count(1),Jfail=scores.count(-1),Jopen=scores.count(0),
                    Jweak=ji.count(-1),Junknown=ji.count(0),Jabs=int(all(z[0]==1 for z in d)),
                    Jabs_undecided=sum(z[0]==0 for z in d),
                    J_by_candidate=''.join({0:'?',-1:'w',1:'+' if dj[1]>0 else ('-' if dj[1]<0 else '?')}[s]
                                       for s,dj in zip(ji,d)),
                    initial_high_m=a[2],delta_high_m=b[2],after_high_m=c[2],rel_high=b[3],
                    Jstep_high_m=maxlin,Jrel_high=max((v[3] for v in live if v[3]!=None),default=0.),
                    disagreement=mismatch))
                h+=1
        assert h==384
        return rows,float(peak)
    rows=[];peaks=[];order=[]
    for arm,seed,col,_,_ in [('direct',0,None,0,0.),*list(all_columns(g,x,I,S,sy,net))]:
        label=arm+'_'+str(seed)
        if label not in KEEP:continue
        group,m=compare_arm(label,col);rows.extend(group);peaks.append(m);order.append(label)
    assert set(order)==set(KEEP)
    table(out/'models'/(g+'.csv'),rows)
    dump(out/'models'/(g+'.json'),dict(g=g,**check.status,methods=order,checks=len(rows),
        radius_max_m=max(width(p) for u,v,w,J in bounds for p in (u,v,w)),
        radius_max_J=max(width(p) for u,v,w,J in bounds for p in J),
        reload_delta_m=max(peaks),pairs_with_different_result=sum(int(v['disagreement']>0) for v in rows),
        case_sha=sha(RES/'columns_cases/delta'/(g+'.npz')),setup_s=ready-begin,centres_s=computed-ready,total_s=clock()-begin))
    print(g,len(rows),round(clock()-begin,2),max(peaks),sum(r['disagreement'] for r in rows),flush=True)
def collect(out,which):
    cost=[jread(out/'models'/(g+'.json')) for g in which]
    table(out/'cost.csv',cost);struct=[]
    for g in which:
        rows=list(read(out/'models'/(g+'.csv')))
        for k in KEEP:
            s=[x for x in rows if x['arm']==k]
            assert len(s)==384
            a=dict(g=g,arm=k,n=len(s))
            for t in ('before','delta','after','rel'):
                for w,y in [(1,'_pass'),(0,'_open'),(-1,'_fail')]:a[t+y]=sum(int(z[t])==w for z in s)
            for t in ('active','Jactive','Jpass','Jfail','Jopen','Jweak','Junknown','Jabs','Jabs_undecided','disagreement'):
                a[t]=sum(int(z[t]) for z in s)
            for t in ('initial_high_m','delta_high_m','after_high_m','rel_high','Jstep_high_m','Jrel_high'):
                a[t]=max(float(z[t] or 0) for z in s)
            struct.append(a)
    table(out/'paired.csv',struct);v=[]
    for k in KEEP:
        a=dict(arm=k,models=len(which));s=[z for z in struct if z['arm']==k]
        for key in list(s[0])[2:]:a[key]=(max if 'high' in key else sum)(z[key] for z in s)
        v.append(a)
    table(out/'summary.csv',v)
    provenance(out/'environment.json',[__file__,ENGINE/'transfer_certificate.py',ENGINE/'row_certificate.py',
            ENGINE/'enclosure.py',ENGINE/'joint_load.py',Path(__file__).with_name('joint_cases.py')])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--models',nargs='+');p.add_argument('--collect',action='store_true')
    a=p.parse_args();which=a.models or base
    if not a.collect:
        net={29:weights('gnn',29)}
        for g in which:
            assert g in base and not (a.out/'models'/(g+'.csv')).exists()
            runone(g,a.out,net)
    collect(a.out,which)

