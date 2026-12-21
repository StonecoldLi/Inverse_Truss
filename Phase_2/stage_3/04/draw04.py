"""Freeze training seats and screen geometry only. Never call previous batch writers."""
from base04 import *
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(old.OLD))
import design02 as des, geometry02 as geo, batch02 as b, admit02
def plan():
    seats=[]
    for i in (4,5):
        for f,count in zip(families,quota[i-1]):
            order=b.rng(3101,'M',f,i,'grid').permutation(5)
            for h in range(count):
                m,n=des.GRIDS[i-1][order[h%5]]
                seats.append(dict(seat_id=f'train_{f}_S{i}_{h+1:02d}',role='train',family=f,scale='S'+str(i),m=m,n=n,
                    purpose='stage3_scale_train',support_prototype=f,h_reference='D' if f=='C2' else 'B',
                    f_reference={'F1':None,'C1':'B','C2':'D'}[f],synthetic_boundary=False))
    it=iter([s['seat_id'] for s in seats])
    mapping=[dict(position=i,S_tag=t,M_tag=t if t in shared else next(it)) for i,t in enumerate(tags)]
    dump('design.json',dict(geometry=3101,position=3102,max_attempts=20,pilot=samples,check=['C06','S300'],seats=seats,mapping=mapping,
        split=sha(S/'00/split_plan.csv'),slots=sha(S/'03/healthy_slots.csv'),source=sha(old.OLD/'design02.py')))
    return seats

def propose(task):
    item,k=task
    tag=item['seat_id'];rng=[3101,'M',tag,'draw' if k==1 else 'retry',k]
    u,v,w=map(float,b.rng(*rng).random(3));a,c,d,e=des.RULES['ratios'][item['family']]
    seat=dict(item,a_m=2.6+.6*u,h_ratio=a+v*(c-a),f_ratio=d+w*(e-d),attempt=k,rng_key=rng)
    r=geo.generate(seat)
    r['l0'].update(generator_config_sha256=sha(R/'design.json'),generator_code_sha256=sha(R/'draw04.py'))
    metrics,errors=geo.inspect(r,seat)
    if not errors:
        z=geo.kin.validate(r,seat,b.rng(3101,tag,'spectrum',k))
        metrics.update(z['summary'])
        if not z['passed'] or metrics['spectrum_review_required']:errors+=z['errors'] or ['spectrum_review_required']
    row={**seat,**metrics, 'errors':errors,'project_id':r['l0']['project_id'],'parent_design_id':r['l0']['parent_design_id'],
         'geometry_id':r['l1']['geometry_id'],'fingerprint':r['l1']['canonical_fingerprint']}
    return row,r

def registry():
    # Geometry-only historical registry. Conditional supports keep the same coordinates.
    items=[b.shape(r,t) for t,r,_ in admit02.historical()]
    prev=b.models();archive={**b.read('phase3_lock.json'),**prev}
    for t,v in archive.items():
        assert b.sha(f'geometries/{t}.json.gz')==v['sha256']
        items.append(b.shape(b.geom(t),t))
    for a in read(old.OLD/'conditional_closure.csv'):
        t=a['tag'];name=a['variant'];s=prev[t]['seat']
        r=b.geom(t) if name=='support' else geo.generate(dict(s,f_ratio=s['f_ratio']*(.95 if name=='rise095' else 1.05)))
        assert r['l1']['geometry_id']==a['geometry_id']
        items.append(b.shape(r,a['variant_id']))
    assert len(items)==296 and set(i.identifier for i in items)==set(b.read('conditional_closure.json.gz')['components'])
    return [(i,b.dedup.shape_index(i)) for i in items]
def run(mode):
    seats=plan()
    if mode=='freeze':return
    assert mode in ('six','rest')
    if mode=='rest':assert js(R/'six_pass.json')['pass']
    batch=[i for i in seats if (i['seat_id'] in samples)==(mode=='six')]
    todo=[i for i in batch if not (work(i['seat_id'])/'accepted.json').exists()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs={i['seat_id']:pool.submit(propose,(i,1)) for i in todo}
        known=registry()
        if mode=='rest':
            for t in samples:
                o=b.shape(b.read(work(t)/'geometry.json.gz'),t)
                known.append((o,b.dedup.shape_index(o)))
        for i in batch:
            t=i['seat_id'];folder=work(t)
            if t not in jobs:
                o=b.shape(b.read(folder/'geometry.json.gz'),t)
                known.append((o,b.dedup.shape_index(o)))
                continue
            for k in range(1,21):
                row,r=jobs[t].result() if k==1 else propose((i,k))
                if not row['errors']:
                    o=b.shape(r,t);idx=b.dedup.shape_index(o)
                    pairs=[b.dedup.compare(a,o,shapes=(ai,idx)) for a,ai in known]
                    row['errors']=['closure_'+a['decision'] for a in pairs if a['decision']!='distinct' or a['hard_source']]
                    table(folder/f'pairs{k}.csv',[{key:z[key] for key in ('left_id','right_id','decision','hard_source','reason','ex_m','el')} for z in pairs])
                dump(folder/f'attempt{k}.json',row)
                if row['errors']:
                    print('reject',t,k,row['errors'],flush=True)
                    assert set(row['errors'])<={'closure_merge','closure_isolate','tube_clearance_violation','insufficient_pyramid_depth'}
                    continue
                group,q=b.dedup.close_groups([o],[])
                assert not q and group[t] not in {rr['parent'] for rr in old.split}
                known.append((o,idx))
                write(folder/'geometry.json.gz',gzip.compress(b.dumps(r).encode(),compresslevel=3,mtime=0))
                dump(folder/'accepted.json',dict(row,parent=group[t],pairs=len(pairs),geometry_sha=sha(folder/'geometry.json.gz')))
                print(t,k,len(pairs),flush=True)
                break
            else:raise ValueError('exhausted '+t)
    if mode=='rest':roster()
def roster():
    cfg=js(R/'design.json')
    rec={**old.records,**{a['seat_id']:js(work(a['seat_id'])/'accepted.json') for a in cfg['seats']}}
    rows=[]
    for a in cfg['mapping']:
        u,v=a['S_tag'],a['M_tag'];s=rec[u]
        row=dict(a,shared=int(u==v),SM_order=s['SM_order'],X_parent=s['X_parent'],pilot25=int(u==v)*int(s['pilot25']),old_C=int(u==v)*int(s['old_C']),
                 S_pilot25=s['pilot25'],S_old_C=s['old_C'],state='H',allowed='H+ train only')
        for arm,t in [('S',u),('M',v)]:
            row.update({arm+'_'+q:rec[t][q] for q in ('parent','family','scale','m','n','bars','geometry_id','project_id','parent_design_id')})
        rows.append(row)
    validate_counts([a['M_tag'] for a in rows],rec,quota)
    for arm in ('S','M'):
        assert len(set(a[arm+'_parent'] for a in rows))==130
        seen={(a[arm+'_m'],a[arm+'_n']) for a in rows}
        for a in rows:
            for b1 in ('S','M'):a[b1+'_grid_in_'+arm]=int((a[b1+'_m'],a[b1+'_n']) in seen)
    table('scale_split.csv',rows)
    table('rejections.csv',[dict(seat_id=s['seat_id'],attempt=k,accepted=int(k==rec[s['seat_id']]['attempt']),
         reason='|'.join(js(work(s['seat_id'])/f'attempt{k}.json')['errors']) or 'accepted') for s in cfg['seats'] for k in range(1,rec[s['seat_id']]['attempt']+1)])
if __name__=='__main__':run(sys.argv[1])
