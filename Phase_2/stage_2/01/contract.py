"""01.1 Read the eight basis solutions, compare against independent C06, never solve OOD."""
from common import *
import io, time
from Phase_2.src.p2_apdl import plan, records
from Phase_2.src.p2_mechanics import sparse_fe as fe

def symmetry(m,F,y):
    c=m['fixed']
    only=np.zeros_like(F['D'])
    only[c]=np.arange(1,len(c)+1)*137.
    rhs={'reverse':-F['C06'],'zero':only*0,'support':only,
         'D+W':F['D']+F['W+X'],'D-W':F['D']-F['W+X']}
    z=fe.solve(m,rhs)
    for k in rhs:
        need(fe.check(m,rhs[k],z[k])['passed'],k)
    for q in Q:
        ref=y['W+X'][q]
        for k,test,want in [
            ('reverse',z['reverse'][q],-y['C06'][q]),('zero',z['zero'][q],0*y['C06'][q]),
            ('support',z['support'][q],-only if q=='R' else 0*y['C06'][q]),
            ('fixed_D_plus',z['D+W'][q]-y['D'][q],ref),
            ('fixed_D_minus',z['D-W'][q]-y['D'][q],-ref),
            ('wind_identity',ref,y['W+Y'][q]+y['W-Y'][q]-y['W-X'][q]),
            ('snow_live',y['S_full'][q],1.2*y['Lr'][q])]:
            a,b=(records.subset(m,v,q) for v in (test,want))
            e=relative(a,b,q)
            need(e["rel"]<=1e-12, f"test:{k}:{q}:{e}")
            yield dict(test=k,channel=q,**e,passed=True)

def prepare(p,t,combos,previous,special):
    seat=p.provenance[t]['seat']
    a=p.arc
    meta=p.parents[seat]
    s=p._model(seat)
    m=fe.build(s['geometry'],s['seat'])
    l=p.loads(t)
    x=p.inputs(t)
    fixed=x['supports'].ravel()
    need(np.array_equal(np.flatnonzero(fixed),m['fixed']) and np.array_equal(m['edges'],x['connectivity'])
         and np.array_equal(x['xyz_m'],m['xyz']) and p.ids(t)==(tuple(m['node_ids']),tuple(m['member_ids'])),t+':order')
    need(tuple(CFG['basis'])==BASIS==tuple(b["id"] for b in l["bases"]) and len(l['combos'])==24,t+':basis')
    folder=DIST/"states"/t
    sol={}
    with np.load(io.BytesIO(a.get(folder/'responses.npz')),allow_pickle=False) as z:
        for k in (*BASIS,"C06"):
            sol[k]={q:z[k+'_'+q] for q in (*Q,'F')}
    labels=a.obj(folder/'l4.json.gz')['labels']
    for label in labels:
        k=label['case_id']
        need(label['status']=='verified' and label['actual_F']==records.fp(m,sol[k]['F']),t+':'+k)
        for ch in label['channels']:
            q=ch['name']
            need(ch['units']==('m' if q=='u' else 'N') and
                np.array_equal(ch['values'],records.subset(m,sol[k][q],q)),t+':channel:'+q)
    need(len(labels)==9 and len({b['case_id'] for b in labels})==9,t+':label_count')
    F={k:y['F'] for k,y in sol.items()}
    for b in l['bases']:
        k=b['id']
        parts={}
        for c in b['components']:
            if c['self_weight']:
                parts.update(c['part_forces_N'])
            else:
                parts[c['physical_source']]=c['force_N']
        need(set(parts)==set(m['parts'][k]) and all(np.array_equal(np.ravel(v),m['parts'][k][name])
             for name,v in parts.items()) and np.array_equal(F[k],m['forces'][k])
             and np.array_equal(np.ravel(b['actual_force_N']),F[k]),t+':part:'+k)
    tests=[]
    for axis in 'XY':
        plus,minus=F['W+'+axis],F['W-'+axis]
        for k,u,v in [('half_sum',(plus+minus)/2,m['parts']['W+'+axis]['suction']),
                      ('half_diff',(plus-minus)/2,m['parts']['W+'+axis]['horizontal'])]:
            e=rel(u,v)
            need(e<=1e-12 and np.linalg.norm(v)>0,'wind:'+t)
            tests.append(dict(test=k+axis,channel='F',rel=e,passed=True))
    for k,u,v in [('wind_identity',F['W+X'],F['W+Y']+F['W-Y']-F['W-X']),
                  ('snow_live',F['S_full'],F['Lr']*1.2)]:
        need(rel(u,v)<=1e-12,k)
        tests.append(dict(test=k,channel='F',rel=rel(u,v),passed=True))
    if special:
        tests.extend(symmetry(m,F,sol))
    C=np.stack(list(combos.values()))
    base={q:np.column_stack([sol[k][q] for k in BASIS]) for q in ('F',*Q)}
    output={k:sol[k] for k in BASIS}
    checks=[]
    for b,(k,c) in zip(l['combos'],combos.items(),strict=True):
        need(k==b['id'] and np.array_equal(c,b['coefficients']),t+':coefficient')
        r={q:arr@c for q,arr in base.items()}
        output[k]=r
        fp=records.fp(m,r['F'])
        old=previous[t,k]
        need(all(old[f]==b[f]==fp[f] for f in fp) and old['passed']=='True',t+':force:'+k)
        check=fe.check(m,r['F'],{q:r[q] for q in Q})
        need(check['passed'] and check['maximum']<=1e-10,t+':balance:'+k)
        info=dict(tag=t,role=p.role,family=meta['family'],scale=meta['scale'],case=k,**fp,
                  fixed_m=check['fixed_m'],free_balance=check['free_balance'],axial=check['axial'],
                  reaction=check['reaction'],maximum=check['maximum'],passed=True)
        if k=='C06':
            for q in ('F',*Q):
                u,v=(z[q] if q=='F' else records.subset(m,z[q],q) for z in (r,sol[k]))
                info[q+'_rel']=rel(u,v) if q=='F' else relative(u,v,q)['rel']
                need(info[q+'_rel']<=1e-12,t+':C06:'+q)
        checks.append(info)
    output['direct']=sol['C06']
    X={k:v for k,v in x.items() if k not in ('actual_force_N','continuous_damage')}
    X.update(F=np.stack([z['F'] for z in output.values()]).reshape(len(output),-1,3),C=C)
    Y={q:[records.subset(m,z[q],q) for z in output.values()] for q in Q}
    pairs=[r for r in p.pairs if r['healthy']==t]
    members=[]
    for pair in pairs:
        k=pair['damaged']
        j=m['member_ids'].index(pair['member_id'])
        a1=p.inputs(k)
        need(np.array_equal(a1['actual_force_N'].ravel(),F['C06']) and
             np.array_equal(np.flatnonzero(a1['continuous_damage']),[j]) and a1['continuous_damage'][j]==.25,'M:'+k)
        y=p.targets(k)
        members.append(j)
        for q in Q:
            Y[q].append(y[q])
    need(len(members)==3 and np.array_equal(F['C06'],x['actual_force_N'].ravel()),'M_pair')
    info=dict(seat=seat,role=p.role,parent=meta['closure_group_id'],family=meta['family'],scale=meta['scale'],
              nodes=len(m['xyz']),bars=len(m['edges']),span=max(float(meta[k]) for k in ('Lx_m','Ly_m')),
              members=members,tags=[t]+[p['damaged'] for p in pairs],ids=[p['member_id'] for p in pairs])
    for name,z in [('x',X),('y',Y)]:
        target=CACHE/f"{t}_{name}.npz"
        np.savez(target,**z)
        info[name+'_sha']=sha(target)
    return info,checks,[dict(tag=t,**r) for r in tests]

def main():
    start=time.perf_counter()
    CACHE.mkdir(exist_ok=True)
    idx,checks,tests={ },[],[]
    coeff=plan.coefficients()
    for role in 'TVBR':
        p=Pilot(role)
        old=p.arc.table(D/'combination_checks.csv')
        prev={(r['state'],r['case']):r for r in old}
        need(len(old)==len(prev)==864,'old_summary')
        first=set()
        for t in p.tags:
            if not t.endswith('_H'): continue
            family=p.parents[p.provenance[t]['seat']]['family']
            idx[t],rows,examples=prepare(p,t,coeff,prev,role=='T' and family not in first)
            first.add(family)
            checks.extend(rows)
            tests.extend(examples)
        print(role,len(idx),round(time.perf_counter()-start,2),flush=True)
    need(len(idx)==36 and len(checks)==864 and {(r["tag"],r["case"]) for r in checks}==set(prev),"coverage")
    table('contract_checks.csv',checks)
    table('load_controls.csv',tests)
    save('index.json',idx)
    save('contract.json',dict(seconds=time.perf_counter()-start,graphs=len(idx),checks=len(checks),
         controls=len(tests),balance_max=max(r['maximum'] for r in checks),
         direct_max={q:max(r[q+'_rel'] for r in checks if r['case']=='C06') for q in ('F',*Q)}))
    print(read("contract.json"))

if __name__=='__main__': main()
