"""Position lineage and force-space audit. No use of responses or changes to evaluation keys."""
from common07 import *
import setup02 as o
from projection import solve,_space
from position_contacts import lattice
from view02 import View
def exposure():
    split=read(S/'04/scale_split.csv')
    src=defaultdict(list)
    positions=[]
    def mark(t,k,x,y,phase):
        src[str(x),str(y)].append((t,k,phase))
        positions.append(dict(tag=t,key=k,x=x,y=y,source=phase))
    for t,pts in o.prior.items():
        locate,_,_=lattice(t,View('dev'))
        for pt in pts:mark(t,pt['load'],*locate(pt['node_id']),'01_point')
    for a in read(S/'02/positions.csv'):
        if a['reference_only']=='0':mark(a['tag'],a['key'],a['x'],a['y'],'02_'+a['position_group'])
    for a in read(S/'04/locations.csv'):mark(a['tag'],a['key'],a['x'],a['y'],'04_M')
    assert len(positions)==216+4*182+120
    for a in read(S/'02/point_contacts.csv'):
        prev=[p for p in src[a['x'],a['y']] if p[2]=='01_point']
        assert int(a['prior_count'])==len(prev)
    table(R/'position_lineage.csv',positions)
    roles=read(S/'04/condition/roster.csv')
    assert all(o.records[r['tag']]['parent']==r['parent'] for r in roles)
    assert {r['tag'] for r in roles}==set(o.cross)
    table(R/'variant_groups.csv',[dict(tag=r['tag'],parent=r['parent'],variant=v,split='dev',source='04/condition') for r in roles for v in ('spacing','section','support')])
    details=[]
    for a in arms:
        extra=a not in ('B00','B10')
        details.append(dict(arm=a,training='M' if a=='M' else 'S',parents=130,slots=50 if extra else 38,
             training_keys='8+30+12' if extra else '8+30',selection='18x(C01-C30,S350,S650,W200,W400)',
             history='01 point probes, 03 4 arms + coefficient/capacity/long controls, 04 S/M + variants C06/S350, 05 structural checks, 06 recovery and cost',
             screen='25 H+ pilot' if a in ('energy','balance') else '',total_open='30x(50+4),09x24 point probes; joint development scope',X='none'))
    table(R/'contact_sources.csv',details)
    return src
def record(D,r,src):
    t=r['tag'];cat=spec(D.name)
    x=inputs(D,r);F=dict(zip(r['keys'].split(),x['F']));free=x['free']
    o.records.setdefault(t,r)
    if D.name=='dev':
        data=load(S/'02/work'/t/'forces.npz')
        ref=data['reference'];dev=F;loc=o.locations(t,'dev')
    else:
        data=load(D/'forces'/(t+'.npz'))
        ref=data['reference'];dev=dict(zip(o.dv,data['mapped_dev']))
        loc=js(D/'forces'/(t+'.json'))
    bases=dict(zip(o.B,ref[:8]))
    T=dict(zip(o.B+['tr/'+k for k in o.addtrain],ref))
    if r['role']=='main':assert max(rel(F[k],bases[k]) for k in o.winds)<1e-12
    cand={k:z for k,z in F.items() if cat[k]['group']!='aux'}
    if r['role']=='main':
        for k,z in F.items():
            if cat[k]['kind']=='W':cand['delta_'+k]=z-F[cat[k]['wind']]
    nn=[]
    for k,c in loc.items():
        history=[a for a in src[c['x'],c['y']] if a[:2]!=(t,k)]
        nn.append(dict(tag=t,key=k,**c,n_contacts=len(history),other_parents=len(set(a[0] for a in history if a[0]!=t)),
                       same_parent=sum(a[0]==t for a in history),contacts=' '.join('/'.join(a) for a in history)))
    seen={k for k in cand if k in o.C or (D.name=='dev' and k in o.primary)}
    # Current validation/evaluation vectors are never projected onto themselves in the contact space.
    common={**T,**{k:dev[k] for k in o.C+o.primary}}
    space={'old8':bases,'mixed20':T,'selected':common,'all_development':{**T,**{k:dev[k] for k in o.dv}}}
    units=[int(pt['free_col0']) for pt in o.prior.get(t,[])]
    rows=[]
    for name,A in space.items():
        present=units if name in ('selected','all_development') else []
        fs=np.column_stack(list(A.values()))[free]
        vec=np.zeros((len(free),len(present)))
        if present:vec[present,np.arange(len(present))]=-1000
        mat=np.column_stack((fs,vec))
        left,_,ev=_space(mat)
        skip=set()
        if name=='selected':skip=seen
        if name=='all_development' and D.name=='dev':skip=set(cand)
        if name=='all_development' and D.name=='test':skip=set(o.C)&set(cand)
        sub=[k for k in cand if k not in skip]
        if sub:
            V=np.column_stack([cand[k][free] for k in sub])
            vals,_,piv=solve(fs,V,present)
            et=norm(V-left@(left.T@V),axis=0)/norm(V,axis=0)
        for k,z in cand.items():
            key=k.removeprefix('delta_');v=z[free]
            derived=k!=key;f=np.zeros_like(z);f[free]=v
            e=(f.reshape(-1,3)**2).sum(1)
            out=dict(tag=t,family=r['family'],scale=r['scale'],role=r['role'],key=k,space=name,group=cat[key]['group'],
              kind=cat[key]['kind'],n_eff=e.sum()**2/(e@e),free_N=norm(v),derived=int(derived),rank=ev['rank'],cutoff=ev['rank_cutoff'],
              ncols=mat.shape[1],selection_contact=int(k in seen),used_development=int(D.name=='dev' or k in o.C),
              skip_self=int(k in skip))
            if k not in skip:
                j=sub.index(k);raw,passraw=vals[j];eta=et[j]
                assert raw<=eta+1e-9
                dist=norm(mat-v[:,None],axis=0)/np.maximum(norm(v),norm(mat,axis=0))
                dup=dist.min()<=1e-8
                dual=passraw and eta>=.30
                out.update(raw_rank=len(piv)+len(present),eta=eta,eta_raw=raw,nearest=min(dist),duplicate=int(dup),dual=int(dual),
                           new_independent=int(dual and not derived and not dup and D.name=='test' and cat[key]['kind'] not in ('combo','coeff') and name=='all_development'))
            rows.append(out)
    return rows,nn
def main(d):
    D=stage(d);src=exposure()
    data=[];pos=[]
    for i,r in enumerate(book(d)):
        a,n=record(D,r,src);data+=a;pos+=n
        if i%5==0:print(i,r['tag'],flush=True)
    if d=='dev':
        prev={(r['tag'],r['key'],r['space']):r for r in read(S/'02/projection_checks.csv') if r['role']=='dev'}
        for r in data:
            if r['space']=='all_development':continue
            p=prev[r['tag'],r['key'],('planned' if r['space']=='selected' else r['space'])]
            if r['skip_self']:assert p['seen_in_reference']=='1';continue
            assert all(abs(r[q]-float(p[q]))<1e-9 for q in ('eta','eta_raw'))
    table(D/'local_contacts.csv',pos);table(D/'projection.csv',data)
    print(len(data),len(pos))
if __name__=='__main__':main(sys.argv[1])
