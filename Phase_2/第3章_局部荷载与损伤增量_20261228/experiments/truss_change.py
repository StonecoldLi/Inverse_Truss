"""Transfer of the fixed-candidate, variable-load problem to 22 development trusses.
Runs without model selection. An existing pair of box trusses shares all force primitives."""
from joint_cases import (np,BR,bridge,members,INPUT,read,load,WEIGHT,exact,reference,SEEDS,weights,
                         JointResponse,all_columns,unit_loads,member_rows,projection,norm,table,dump,provenance,
                         ENGINE,Path,RES,argparse,clock,assert_fresh)
from row_certificate import RowAudit,verdict,upper,lower
from collections import defaultdict
from projection_check import checked_projection
from output_space import right,projected
import hashlib

def materials():
    for g in BR:
        if int(g[1:])<100:continue
        z=int(g[1:]);x=bridge(g)
        I=members(x,g)[0];u=x['rank_R']
        freeZ=x['free'][x['free']%3==2]//3
        assert set(u)==set(freeZ)
        yield 'triangle',g,g,z,x,I,u,['Gtop','Lat']
    pairs={}
    for w in read(INPUT/'topology/index.csv'):
        if w['family']!='T':continue
        g=w['case'];p=w['base'];z=int(g[3:5])*10+int(g[6])+200
        x=load(INPUT/'topology'/(g+'.npz'),w['sha'])
        if p in pairs:
            assert all(np.array_equal(pairs[p][k],x[k]) for k in ('xyz_m','F','node_ids','free'))
        else:pairs[p]=x
        rng=np.random.default_rng(78100+z)
        u=rng.permutation(x['free'][x['free']%3==2]//3)
        I=np.hstack([rng.choice(np.flatnonzero(x['member_role']==q),3,replace=False)
                     for q in ('chord','cross_frame','side_brace','cross_brace')])
        yield 'box_'+w['side'],g,p,z,x,I,u,['V','H']

def forcing(z,x,ids):
    rng=np.random.default_rng(78200+z)
    n=32;pts=x['xyz_m']
    assert len(ids)>=16 and len(set(ids))==len(ids)
    for p,kind in [(1,'point'),(2,'pair'),(8,'patch'),(16,'scattered')]:
        idx=np.array([rng.choice(12,4,replace=False) for _ in range(n)])
        loss=rng.uniform(.0001,.25,(n,4))
        coeff=np.column_stack([np.ones(n),rng.uniform(-1,1,n)])
        nodes=np.array([rng.choice(ids,p,replace=False) for _ in range(n)])
        forces=rng.normal(size=(n,p,3))
        if p==2:
            forces[:,:,:2]=0.;forces[:,:,2]=[1.,-1.]
        if p==8:
            for j,selected in enumerate(nodes[:,0].copy()):
                length=norm(pts[ids]-pts[selected],axis=1)
                use=np.argsort(length,kind='stable')[:8];nodes[j]=ids[use]
                taper=1./(1.+length[use]/max(length[use].mean(),1.e-12))
                forces[j]=taper[:,None]*[.45,.15,-1.]
        forces*=1000./norm(forces,axis=2).sum(axis=1)[:,None,None]
        assert abs(norm(forces,axis=2).sum(axis=1)-1000.).max()<1e-10
        assert all(len(set(u))==len(u) for u in nodes)
        for mode in ('pure','M'):
            yield kind,mode,(nodes,forces,idx,loss,coeff if mode!='pure' else None,None)

def spaces(z,x,I,S,sy,nets):
    from output_space import right,projected,full_force,correct
    from graphnet import predict
    from core import system,jread
    from bounded import prepare
    b,c,k,K,lu=sy
    J=unit_loads(len(x['free']),S)
    A=member_rows(b,k,I).T.toarray()
    W=np.column_stack([J,A])
    aux=np.random.default_rng(78300+z).choice(np.setdiff1d(np.arange(len(k)),I),len(I),replace=False)
    yield 'direct',0,None
    for tag,H in [('other',member_rows(b,k,aux).T.toarray()),('aligned',A)]:
        yield tag,0,lu.solve(np.column_stack([J,H]))
    sy=system(x)
    W=right(sy,I,S)
    cfg=jread(RES/'bounded/bounded.json')
    op,h=prepare(x,cfg['cut'],True,sy)
    for key,short in [('weights','trained'),('standard','fixed')]:
        for n,Y in correct(x,op,W,cfg[key],(1,2,4)):
            yield short+str(n),0,Y
    for n,Y in correct(x,op,W,cfg['weights'],(1,2),.5*(op.J@(op.JT@W))):
        yield 'block'+str(n),0,Y
    for seed,net in nets.items():
        y=predict(net,x,full_force(x,W))[0].T
        yield 'network',seed,y
        for n,Y in correct(x,op,W,cfg['weights'],(1,2),y):
            yield 'warm'+str(n),seed,Y

def tabulate(r):
    act=[v for v in r if v['active']]
    return dict(n=len(r),before01=sum(v['err0']<=.01 for v in r),after01=sum(v['err1']<=.01 for v in r),
           active=len(act),pass_rel=sum(v['rel']<=.02 for v in act),pass_abs=sum(v['errd']<=.01 for v in r),
           Jactive=sum(v['Ja'] for v in r),Jpass=sum(v['Jp'] for v in r),Jabs=sum(v['Jpeak_step']<=.01 for v in r),
           high_before=max(v['err0'] for v in r),high_after=max(v['err1'] for v in r),high_delta=max(v['errd'] for v in r),
           high_rel=max((v['rel'] for v in act),default=0.),high_Jstep=max(v['Jpeak_step'] for v in r),
           verified=sum(v['cert']==1 for v in r),exceeds=sum(v['cert']==-1 for v in r),
           undecided=sum(v['cert']==0 for v in r),
           mismatch=sum(1 for v in r if v['cert'] and (v['cert']==1)!=(v['errd']<=.01)))

def run(out,which=None):
    assert_fresh(out);net={s:weights('gnn',s) for s in SEEDS}
    models=[];t0=clock();fail=[];subjects=[];seen={}
    for family,g,parent,z,x,I,order,keys in materials():
        if which and g not in which:continue
        S=np.searchsorted(x['free'],3*order[:8]+2)
        assert np.array_equal(x['free'][S],3*order[:8]+2) and len(I)==12
        F=x['F'][[list(x['keys']).index(k) for k in keys]]
        _,sy=exact(x,F,True)
        opts=list(forcing(z,x,order))
        ins=[]
        for kind,mode,(nodes,P,id,d,c,w) in opts:
            for j,n in enumerate(nodes):
                ins.append(dict(kind=kind,mode=mode,row=j+1,first=keys[0],first_factor=int(c is not None),second=keys[1],
                   second_factor=0. if c is None else c[j,1],member_ids=' '.join(map(str,x['member_ids'][I[id[j]]])),
                   loss=' '.join(map(str,d[j])),node_ids=' '.join(map(str,x['node_ids'][n])),forces_xyz_N=' '.join(map(str,P[j].ravel()))))
        bit=hashlib.sha256()
        for _,_,args in opts:
            for v in args:
                if v is not None:bit.update(v.tobytes())
        if parent in seen:assert seen[parent]==bit.hexdigest()
        seen[parent]=bit.hexdigest()
        table(out/'inputs'/(g+'.csv'),ins)
        gold=[reference(x,F,sy,I,S,q) for k,m,q in opts]
        audit=RowAudit(x,I,S,F)
        centres=[[audit.centre(nodes[j],p[j],idx[j],d[j],None if c is None else c[j]) for j in range(len(nodes))]
                 for _,_,(nodes,p,idx,d,c,_) in opts]
        subjects.append(dict(group=family,model=g,parent=parent,hash_forcing=bit.hexdigest(),stations=' '.join(map(str,x['node_ids'][order[:8]])),
                       candidates=' '.join(map(str,x['member_ids'][I])),defect=audit.status['inverse_defect_inf'],
                       radius_max_m=upper(max(c[2] for a in centres for c in a))))
        observations=[];count=0
        W=right(sy,I,S)
        for arm,seed,trial in spaces(z,x,I,S,sy,net):
            count+=1;meta=dict(group=family,model=g,parent=parent,arm=arm,seed=seed)
            try:
                if trial is None:
                    col=None
                    diag=dict(rank=np.linalg.matrix_rank(W),original=0.,retry=0,second=0.,singular_ratio='',nonzero=int(sum(norm(W,axis=0)>0)))
                else:
                    col,diag=checked_projection(sy,W,trial)
                    try:
                        raw,r0,h0=projected(sy,W,trial)
                        assert not diag['retry'] and diag['rank']==r0 and h0==diag['original']
                        assert np.array_equal(raw,col)
                    except ValueError as orig:
                        assert str(orig)=='Energy projection unstable' and diag['retry']==1
                lib=JointResponse(x,sy if col is None else (*sy[:4],None),I,S,F,columns=col)
                cases=[]
                for (kind,mode,q),ref,bnds in zip(opts,gold,centres):
                    u,du,v,J=lib.batch(*q,jacobian=True)
                    u0,x0,v0,J0=ref
                    assert all(np.isfinite(a).all() for a in (u,du,v,J,u0,x0,v0,J0))
                    m=norm(u0,axis=1);sig=norm(x0,axis=1)
                    eps=np.maximum(1.e-12,m*1.e-9)
                    je=norm(J-J0,axis=1);js=norm(J0,axis=1);ja=js*1.e-4>eps[:,None]
                    dist=norm(du-x0,axis=1)
                    for j in range(len(sig)):
                        l,h,c=verdict(bnds[j],du[j])
                        cases.append(dict(arm=arm,seed=seed,kind=kind,mode=mode,row=j+1,initial=m[j]*1.e6,change=sig[j]*1.e6,
                            active=int(sig[j]>eps[j]),err0=abs(u[j]-u0[j]).max()*1.e6,
                            err1=abs(v[j]-v0[j]).max()*1.e6,errd=abs(du[j]-x0[j]).max()*1.e6,
                            rel=dist[j]/sig[j] if sig[j]>eps[j] else None,
                            Ja=int(ja[j].sum()),Jp=int((ja[j]&(je[j]<=.02*js[j])).sum()),Jpeak_step=abs(J[j]-J0[j]).max()*100.,
                            lo=lower(l*10**6),hi=upper(h*10**6),cert=c))
                assert len(cases)==256
                observations.extend(cases)
                models.append(dict(**meta,**diag,**tabulate(cases)))
            except (ValueError,np.linalg.LinAlgError) as ex:
                fail.append(dict(**meta,msg=str(ex)))
        assert count==20
        table(out/'scores'/(g+'.csv'),observations)
        print(g,len(observations),len(fail),round(clock()-t0,1),flush=True)
    table(out/'models.csv',models);table(out/'subjects.csv',subjects)
    dump(out/'failures.json',fail)
    z=defaultdict(list)
    for r in models:
        for group in ['all',r['group']]:
            z[(group,r['arm'],r['seed'])].append(r)
    agg=[]
    for (group,arm,seed),r in z.items():
        u=dict(group=group,arm=arm,seed=seed,models=len(r),parents=len(set(v['parent'] for v in r)),
               min_rank=min(v['rank'] for v in r),max_rank=max(v['rank'] for v in r))
        for k in ['n','before01','after01','active','pass_rel','pass_abs','Jactive','Jpass','Jabs','verified','exceeds','undecided','mismatch']:
            u[k]=sum(int(v[k]) for v in r)
        for k in ['high_before','high_after','high_delta','high_rel','high_Jstep']:u[k]=max(v[k] for v in r)
        u.update(raw_failed_models=sum(v['retry'] for v in r),raw_failed_queries=256*sum(v['retry'] for v in r),
             raw_abs=sum(v['pass_abs'] for v in r if not v['retry']),raw_rel=sum(v['pass_rel'] for v in r if not v['retry']),
             raw_Jpass=sum(v['Jpass'] for v in r if not v['retry']),
             original_max=max(v['original'] for v in r),second_max=max(v['second'] for v in r))
        agg.append(u)
    table(out/'summary.csv',agg)
    both=[]
    valid=defaultdict(set)
    for v in models:
        if not v['retry']:valid[v['model']].add((v['arm'],v['seed']))
    ids={g for g,group in valid.items() if len(group)==20}
    for aggkey,r in z.items():
        group,arm,seed=aggkey;common=[a for a in r if a['model'] in ids]
        obj=dict(group=group,arm=arm,seed=seed,completing_models=len(common))
        for k in ['n','before01','after01','active','pass_rel','pass_abs','Jactive','Jpass','Jabs']:
            obj[k]=sum(int(w[k]) for w in common)
        both.append(obj)
    table(out/'common.csv',both)
    provenance(out/'environment.json',[__file__,Path(__file__).with_name('joint_cases.py'),ENGINE/'joint_load.py',
             ENGINE/'row_certificate.py',ENGINE/'output_space.py',ENGINE/'projection_check.py',RES/'bounded/bounded.json'])
    if not which:assert len(subjects)==34 and len(seen)==22
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--models',nargs='+')
    a=p.parse_args();run(a.out,a.models)

