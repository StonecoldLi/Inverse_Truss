"""Frozen candidate procedure. Run the quota and registry audit without drawing a test structure."""
from common07 import *
import draw04 as d
import grid_check as g
import gzip
from concurrent.futures import ProcessPoolExecutor
b=d.b
def pools():
    pilot=js(S.parent/'configs/pilot_36_seats.json')['scale_grid']
    plan=read(S/'00/split_plan.csv');sm=read(S/'04/scale_split.csv')
    grids={h:{(a[h+'_family'],int(a[h+'_m']),int(a[h+'_n'])) for a in sm} for h in 'SM'}
    union={(m,n) for s in grids.values() for f,m,n in s}
    sources=[]
    for i,items in enumerate(d.des.GRIDS):
        sc=f'S{i+1}';p=pilot[sc];lo,hi=p['members_inclusive']
        early={tuple(p[k]) for k in ('regular','aspect','thickness','boundary')}
        boundary=set(items)|early
        unseen=sorted(g.bounds_pool(boundary,lo,hi)-boundary-union)
        assert len(unseen)==(2,6,19,19,30)[i]
        for kind,group in [('design',sorted(items)),('outside_design_unseen_train',unseen)]:
            for f in d.families:
                for m,n in group:
                    x=dict(family=f,scale=sc,m=m,n=n,bars=m*n*8,grid_class=kind,train_any=int((m,n) in union))
                    for a in 'SM':
                        x[a+'_grid']=int((f,m,n) in grids[a])
                        x[a+'_size']=int((m,n) in {(u,v) for _,u,v in grids[a]})
                        x[a+'_scale']=int(any(v[a+'_scale']==sc for v in sm))
                    sources.append(x)
    return sources
def registry():
    base=d.registry()
    def add(x):base.append((x,b.dedup.shape_index(x)))
    for r in read(S/'04/scale_split.csv'):
        if r['shared']=='1':continue
        t=r['M_tag'];add(b.shape(b.read(S/'04/work'/t/'geometry.json.gz'),t))
    for path in (S/'04/condition/data').glob('*_spacing.npz'):
        with np.load(path,allow_pickle=False) as z:
            add(b.dedup.Geometry(path.stem,z['xyz_m'],z['connectivity']))
    for path in (S/'05/sample52/arrays').glob('*.npz'):
        with np.load(path,allow_pickle=False) as z:
            add(b.dedup.Geometry('05_'+path.stem,z['xyz_m'],z['connectivity']))
    assert len(base)==296+52+9+48
    return base
def pilot():
    pool=pools();table(R/'dev/grid_exposure_plan.csv',pool)
    old=registry()
    table(R/'dev/historical.csv',[dict(identifier=x.identifier,nodes=len(x.xyz),bars=len(x.edges),project=x.project,parent=x.parent) for x,i in old])
    print('prior shapes',len(old),'eligible grid rows',len(pool))
def seats():
    res=[];pool=pools()
    for sc,f,kind in product(['S1','S2','S3','S4','S5'],d.families,['design','outside_design_unseen_train']):
        z=[a for a in pool if (a['family'],a['scale'],a['grid_class'])==(f,sc,kind)]
        order=b.rng(3101,'07',f,sc,kind).permutation(len(z))[:2]
        for j,ix in enumerate(order):
            n=j+(1 if kind=='design' else 3)
            res.append(dict(z[ix],seat_id=f'exam_{f}_{sc}_{n:02d}',slot=j+1,role='test',purpose='stage3_independent07',
                support_prototype=f,h_reference='D' if f=='C2' else 'B',f_reference={'F1':None,'C1':'B','C2':'D'}[f],synthetic_boundary=False))
    assert len(res)==60 and len({(r['family'],r['m'],r['n']) for r in res})==60
    return res
def propose(task):
    item,k=task
    tag=item['seat_id'];rng=[3101,'07',tag,'draw' if k==1 else 'retry',k]
    u,v,w=map(float,b.rng(*rng).random(3));a,c,lo,hi=d.des.RULES['ratios'][item['family']]
    seat=dict(item,a_m=2.6+.6*u,h_ratio=a+v*(c-a),f_ratio=lo+w*(hi-lo),attempt=k,rng_key=rng)
    r=d.geo.generate(seat)
    r['l0'].update(generator_config_sha256=sha(R/'test/design.json'),generator_code_sha256=sha(R/'draw07.py'))
    metrics,errors=d.geo.inspect(r,seat)
    if not errors:
        z=d.geo.kin.validate(r,seat,b.rng(3101,'07',tag,'spectrum',k))
        metrics.update(z['summary'])
        if not z['passed'] or metrics['spectrum_review_required']:errors+=z['errors'] or ['spectrum_review_required']
    row={**seat,**metrics,'errors':errors,'project_id':r['l0']['project_id'],'parent_design_id':r['l0']['parent_design_id'],
         'geometry_id':r['l1']['geometry_id'],'fingerprint':r['l1']['canonical_fingerprint']}
    return row,r
def draw():
    D=stage('test')
    assert not (D/'locked.json').exists()
    chosen=seats();dump(D/'design.json',chosen)
    known=registry();tally=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs={i['seat_id']:pool.submit(propose,(i,1)) for i in chosen if not (D/'geometry'/i['seat_id']/'accepted.json').exists()}
        for item in chosen:
            t=item['seat_id'];p=D/'geometry'/t
            if (p/'accepted.json').exists():
                x=b.shape(b.read(p/'geometry.json.gz'),t);known.append((x,b.dedup.shape_index(x)))
                continue
            for k in range(1,21):
                row,r=jobs[t].result() if k==1 else propose((item,k))
                if not row['errors']:
                    x=b.shape(r,t);idx=b.dedup.shape_index(x)
                    pairs=[b.dedup.compare(a,x,shapes=(ai,idx)) for a,ai in known]
                    row['errors']=['closure_'+a['decision'] for a in pairs if a['decision']!='distinct' or a['hard_source']]
                    table(p/f'pairs{k}.csv',[{key:z[key] for key in ('left_id','right_id','decision','hard_source','reason','ex_m','el')} for z in pairs])
                dump(p/f'attempt{k}.json',row)
                if row['errors']:
                    print(t,k,row['errors'],flush=True)
                    if k>=3 and 'spectrum_review_required' in row['errors']:raise RuntimeError('review')
                    continue
                groups,q=b.dedup.close_groups([x],[])
                assert not q and groups[t] not in {a['parent'] for a in d.old.split}
                known.append((x,idx))
                write(p/'geometry.json.gz',gzip.compress(b.dumps(r).encode(),compresslevel=3,mtime=0))
                dump(p/'accepted.json',dict(row,parent=groups[t],pairs=len(pairs),geometry_sha=sha(p/'geometry.json.gz')))
                print(t,k,len(pairs),flush=True);break
            else:raise ValueError('physical quota unavailable: '+t)
    allrows=[]
    for i,item in enumerate(chosen):
        p=D/'geometry'/item['seat_id'];r=js(p/'accepted.json');assert r['pairs']==405+i
        for j in range(1,r['attempt']+1):
            err=js(p/f'attempt{j}.json')['errors']
            tally.append(dict(tag=item['seat_id'],attempt=j,errors=' '.join(err),accepted=int(not err)))
        allrows.append({k:r[k] for k in [*item,'parent','attempt','geometry_id','a_m','h_ratio','f_ratio','pairs','lambda_min_n_per_m','kappa','geometry_sha']})
    assert len({r['parent'] for r in allrows})==60
    table(D/'roster.csv',allrows);table(D/'attempts.csv',tally)
if __name__=='__main__':{'quota':pilot,'test':draw}[sys.argv[1]]()
