"""Offline verification of all J predictions, for the exact superposition of specified binary inputs."""
from joint_cases import *
from row_certificate import RowAudit,upper,lower,verdict
import csv

def audit(g,out):
    x=bridge(g);F=x['F'];I=members(x,g)[0];S=stations(x,g,35,'Z')[:8]
    s0=clock()
    lib=RowAudit(x,I,S,F,WEIGHT)
    start=clock();print(g,'setup',round(start-s0,2),flush=True)
    predictions=load(RES/'columns_cases/delta'/(g+'.npz'))
    assert len(predictions)==18 and all(a.shape==(384,8) for a in predictions.values())
    cursor=0;result=[];cost=0.
    for kind,mode,args in design(g,x):
        nodes,P,idx,d,c,grav=args
        for i in range(len(nodes)):
            t=clock()
            z=lib.centre(nodes[i],P[i],idx[i],d[i],c[i] if c is not None else None,grav[i] if grav is not None else None)
            cost+=clock()-t
            rec=dict(g=g,kind=kind,mode=mode,row=i+1,radius_m=upper(z[2]))
            for name,Y in predictions.items():
                a,b,h=verdict(z,Y[cursor])
                rec[name+'_min_um']=lower(a*10**6);rec[name+'_max_um']=upper(b*10**6)
                rec[name+'_status']=h
            result.append(rec);cursor+=1
    assert cursor==384
    storage=out/'models'
    table(storage/(g+'.csv'),result)
    stats=dict(g=g,**lib.status,prepare_s=start-s0,centres_s=cost,overall_s=clock()-s0,
         increments_sha=sha(RES/'columns_cases/delta'/(g+'.npz')))
    dump(storage/(g+'.json'),stats)
    print(g,'all',round(clock()-s0,2),flush=True)

def collect(out,which):
    data=[]
    samples=[jread(out/'models'/(g+'.json')) for g in which]
    table(out/'cost.csv',samples)
    for g in which:
        local=read(out/'models'/(g+'.csv'))
        labels=[k[:-7] for k in local[0] if k.endswith('_status')]
        assert len(labels)==18
        oscores={(z['arm']+'_'+z['seed'],z['kind'],z['mode'],z['row']):z['accept_abs'] for z in read(RES/'columns_cases/scores'/(g+'.csv'))}
        oscores.update({('direct_0',z['kind'],z['mode'],z['row']):z['accept_abs'] for z in read(RES/'joint_cases/scores'/(g+'.csv')) if z['arm']=='direct'})
        assert len(oscores)==len(labels)*384
        for arm in labels:
            dec=[int(z[arm+'_status']) for z in local]
            mismatch=sum(v and int(v>0)!=int(oscores[arm,z['kind'],z['mode'],z['row']]) for v,z in zip(dec,local))
            data.append(dict(g=g,arm=arm,n=len(local),inside=dec.count(1),outside=dec.count(-1),open=dec.count(0),
               mismatch=mismatch,peak_m=max(float(z['radius_m']) for z in local),
               largest_upper_um=max(float(z[arm+'_max_um']) for z in local),
               largest_lower_um=max(float(z[arm+'_min_um']) for z in local)))
    table(out/'models.csv',data)
    final=[]
    for arm in labels:
        rows=[z for z in data if z['arm']==arm]
        rec=dict(arm=arm,models=len(rows))
        for k in ('n','inside','outside','open','mismatch'):rec[k]=sum(y[k] for y in rows)
        for k in ('peak_m','largest_upper_um','largest_lower_um'):rec[k]=max(y[k] for y in rows)
        final.append(rec)
    table(out/'audit.csv',final)
    provenance(out/'environment.json',[__file__,ENGINE/'enclosure.py',ENGINE/'row_certificate.py'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--models',nargs='+')
    p.add_argument('--collect',action='store_true')
    a=p.parse_args();which=a.models or base
    if not a.collect:
        for g in which:
            assert g in base and not (a.out/'models'/(g+'.csv')).exists()
            audit(g,a.out)
    collect(a.out,which)

