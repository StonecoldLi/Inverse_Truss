"""S3-05, static paperwork only. Default mode never writes or executes a model."""
from pathlib import Path
import csv
from hashlib import sha256
from io import StringIO
import json
import sys
from xml.etree import ElementTree as ET

W = Path(__file__).resolve().parent
P = W.parents[2]
T = P/'stage_3'
INDEX = T/'S3-04/work/v1_1/library.json'
V = T/'前期思考/ver_2'
Y = V/'cylindrical_load_envelope_audit.csv'
A = V/'verification_summary.json'
B = T/'S3-01/work'
G = set(range(25,35))

def require(test, key):
    if not test:
        raise ValueError(key)

def digest(path):
    with path.open('rb') as f:
        h = sha256()
        for chunk in iter(lambda:f.read(1<<20), b''):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def encode(rows):
    out = StringIO(newline='')
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('utf-8-sig')

def ceilpct(n,r):
    return (n*r+99)//100

def accounts():
    require(digest(INDEX)=='2d6db7a5be9a5395934cb59a849cd81ea6960bd5350fd4f2b25a8a3b02794634','index version')
    index=json.loads(INDEX.read_text(encoding='utf-8-sig'))
    require(index['complete'] and not index['missing'],'graph coverage')
    require(index['design_load_ids']==['C06','WX','WY','AY','skew30','skew45','skew60'],'load order')
    graphs=index['graphs']
    require(len(graphs)==10 and {x['g'] for x in graphs}==G,'graph keys')
    split={int(x['g']):x for x in read(B/'split.csv') if x['cylinder10']=='1'}
    require(set(split)==G and len({s['cluster'] for s in split.values()})==10,'mother units')
    registers, budget, grid=[],[],[]
    for x in sorted(graphs,key=lambda a:a['g']):
        g,n=x['g'],x['nZ']
        require(x['file']==f'../design/G{g}.npz','pack name')
        pack=(INDEX.parent/x['file']).resolve()
        require(pack==T/'S3-04/work/design'/f'G{g}.npz','pack location')
        # Check exact bytes only. No NPZ member is opened or deserialized.
        require(digest(pack)==x['sha256'],('pack bytes',g))
        p=ceilpct(n,35)
        b=12*p
        q=b//18
        require((p,b,q,b-18*q,18*p)==tuple(x[k] for k in
            ('p_XYZ35','max_scalars','max_stations_XYZ_3L','unused_scalars_XYZ_3L','same_sites_XYZ_3L')),g)
        require([n,x['n_members'],p,b,18*p,ceilpct(n,55)]==
                [int(split[g][k]) for k in ('free_z','members','p_XYZ35','scalars_XYZ35','scalars_3load_XYZ35','p_Z55')],('01 counts',g))
        registers.append(dict(g=g,cluster=split[g]['cluster'],nZ=n,n_free=x['n_free'],
            members=x['n_members'],lower_candidates=x['role_counts']['lower_chord'],
            p35=p,cap=b,three_sites=q,three_used=18*q,three_unused=b-18*q,
            three_same=18*p,sha256=x['sha256'],file_from_index=x['file']))
        # Each account is instantiated separately by every design referencing it.
        for key,L,stations,mask,k,nd in [
            ('B2',2,p,'XYZ',0,3*p),
            *[(f'M{k}',2,p,'XYZ_minus_k_components',k,3*p-k) for k in (1,2,4)],
            ('Tfix',3,q,'XYZ',0,3*q),('Tplus',3,p,'XYZ',0,3*p),
            ('Cut',2,q,'XYZ',0,3*q),('Z55',2,ceilpct(n,55),'Z',0,ceilpct(n,55)),
            ('Full',2,'NA','free0_all',0,x['n_free'])]:
            frame=nd+k
            total=2*L*frame
            budget.append(dict(g=g,account=key,nZ=n,cap=b,loads=L,load_applications=2*L,
                ref_frames_per_load=1,current_frames_per_load=1,repeats=0,reinstall=0,
                prefix_sites=stations,directions=mask,disp_per_frame=nd,strain_per_frame=k,
                sd_um='1.25',sd_microstrain='1_assumed' if k else 'NA',
                ref_scalars=L*frame,current_scalars=L*frame,scalars=total,unused=max(0,b-total),
                over=max(0,total-b),budget_class='resource_only' if total>b else 'within_cap',
                record='plan_only'))
        pf={item['pct']:item for item in x['prefixes']}
        require(set(pf)=={1,10,35,55,100} and len(x['prefixes'])==5,'prefixes')
        for r,t in sorted(pf.items()):
            z=ceilpct(n,r)
            require([z,4*z,12*z,12*z>b]==[t[k] for k in
                ('stations','scalars_Z_2L','scalars_XYZ_2L','XYZ_2L_over_budget')],('prefix',g,r))
            for arm in ('R','J'):
                for axis in ('XYZ','Z'):
                    h=2*z*len(axis)
                    grid.append(dict(g=g,arm=arm,pct=r,nZ=n,sites=z,
                        order='O' if arm=='R' else 'A(g)',load2='WX' if arm=='R' else 'j(g)',
                        directions=axis,loads=2,load_applications=4,ref_frames_per_load=1,
                        current_frames_per_load=1,repeats=0,reinstall=0,sd_um='1.25',
                        ref_scalars=h,current_scalars=h,scalars=2*h,cap=b,over=max(0,2*h-b),
                        use='resource_only' if 2*h>b else ('main' if axis=='XYZ' and r==35 else 'explore'),
                        record='plan_only'))
    require([sum(x[k] for x in registers) for k in
             ('members','nZ','lower_candidates','cap','three_used','three_unused','three_same')]
            ==[18128,4484,4244,18900,18864,36,28350],'aggregate resource ledger')
    return {'graphs.csv':registers,'budget.csv':budget,'station_grid.csv':grid}

def evidence():
    y=read(Y)
    require(len(y)==10 and {int(x['g']) for x in y}==G,'historical keys')
    hist=json.loads(A.read_text(encoding='utf-8-sig'))['exp1_cylindrical_summary']
    require((hist['total_members'],hist['ver1_unweighted_blind_99'])==(18128,99),'historical denominator')
    bounds=hist['load_upper_bounds']
    for key in ('orig_WX','swap_WY','swap_AsymY','3L_WY_full'):
        require(sum(int(x['lowD_'+key]) for x in y)==bounds[key]['lowD_rods_d10'],key)
    require(sum(int(x['ver1_unweighted_blind']) for x in y)==99,'old weak group')
    ret=[dict(g=x['g'],source_row=i,scope='historical_full_free',loads='C06+WX',
         projection='per_load_scale',members=x['m_members'],median=x['loadproj_ret_median'],
         p05=x['loadproj_ret_p05'],minimum=x['loadproj_ret_min'],
         denominator_rule='old_den_le_1e-30_sets_ratio_1',zero_count='unreported',
         sparse_inference='not_applicable',source='Y') for i,x in enumerate(y,2)]
    pilots=[dict(source='A',layout=key,scope='historical_full_free',members=18128,
         lowD_10=v['lowD_rods_d10'],weak_group=99,above_or_equal_from_weak=v['ver1_99_rescued'],
         approx_bound_pct=v['cont_upper_bound_pct'],lambda_old=v['dual_lambda'],
         caveat=('relaxation_only' if key.endswith('_eq') else
                 'extra_load' if key.endswith('_full') else 'two_loads'),
         exclusion='no') for key,v in bounds.items()]
    return {'retention.csv':ret,'pilot.csv':pilots}

def tables():
    result=accounts()
    result.update(evidence())
    return result

def main():
    require(sys.argv[1:] in ([],['--init-static']), 'arguments')
    init=bool(sys.argv[1:])
    if not init:
        manifest=json.loads((W/'delivery.json').read_text(encoding='utf-8'))
        require(digest(W/'access.csv')==manifest['sha256']['access.csv'],'source ledger version')
        for src in read(W/'access.csv'):
            path=(P/src['relative_to_Phase_3']).resolve()
            require(P in path.parents and digest(path)==src['sha256'],src['id'])
    data=tables()
    if init:
        require(all(not (W/name).exists() for name in data),'existing registration, no overwrite')
        for name,rows in data.items():
            with (W/name).open('xb') as f:
                f.write(encode(rows))
    for name,rows in data.items():
        require((W/name).read_bytes()==encode(rows),name)
    designs=read(W/'designs.csv')
    pair=read(W/'paired.csv')
    ids={x['id'] for x in designs}
    require(len(ids)==len(designs)==26,'design keys')
    require({x['account'] for x in designs}=={x['account'] for x in data['budget.csv']},'accounts')
    require(all(x['compare_to'] in ids|{'anchor'} for x in designs),'reference')
    require(len({x['pair_id'] for x in pair})==len(pair),'contrast keys')
    require(all(x['new'] in ids and x['ref'] in ids for x in pair if x['operation']=='difference'),'contrast arms')
    require([(x['new'],x['ref']) for x in pair if x['pair_id']=='main']==[('J','R')],'confirmatory family')
    require(all('AX' not in x['load_recipe'] for x in designs),'excluded load')
    svg=ET.parse(W/'frontier.svg')
    for row in data['graphs.csv']:
        node=svg.find(".//*[@id='G%d']"%row['g'])
        for label,k in [('nZ','nZ'),('p','p35'),('q','three_sites'),('cap','cap'),
                        ('3l-limited','three_used'),('unused','three_unused'),('3l-same','three_same')]:
            require(node is not None and int(node.get('data-'+label))==row[k],('chart',row['g'],k))
    source={x['id']:x['sha256'] for x in read(W/'access.csv')}
    require(len(source)==47,'source count')
    gates=read(W/'failures.csv')
    require({x['id'] for x in gates}=={f'G{i:02d}' for i in range(1,17)} and len(gates)==16,'gate keys')
    pins=(T/'S3-02/work/v1_2/gate.py').read_text(encoding='utf-8-sig').splitlines()[13:17]
    require(all(source[k] in '\n'.join(pins) for k in ('B','BI','BC')),'B companion files')
    require([int(x['above_or_equal_from_weak']) for x in data['pilot.csv'] if x['layout']=='swap_WY']==[95],'old WX/WY rows')
    require(all(int(x['lowD_swap_WY'])>int(x['lowD_orig_WX']) for x in read(Y)),'historical direction')
    stream,=[s for s in read(B/'evaluation/streams.csv') if s['task']=='S3-05']
    names='pilot selection cal_H test_H test_D label_cal mother_boot recal_boot aux'.split()
    require(stream['status']=='reserved_unused' and [int(stream[k]) for k in names]==list(range(326120501,326120510)),'reserved stream record')
    print('Static records only:',{name:len(rows) for name,rows in data.items()})
    print('Design recipes:',len(ids),'contrast definitions:',len(pair),'nominal packs checked by digest: 10')
    if not init:
        for name,expected in manifest['sha256'].items():
            require(Path(name).name==name and digest(W/name)==expected,name)
        print('Pinned source and delivery digests match. No experiments or signatures verified.')

if __name__=='__main__':
    main()
