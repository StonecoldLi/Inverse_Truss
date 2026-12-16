"""Read-only E checks for manifests, JUnit, access traces, timing and recorded validation.

The independent inventory pin covers ID, layer, fixture, cohort, expected reason
and order for v1.2. Removing the same case from pytest and the generator still fails.
The two D/DR pins below cover only the preflight input roster and offline controls for
this frozen parent. No device runtime is imported by verify().
"""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .. import pilot as ctl
from ..p2_schema.acceptance import parse_junit
from . import dataset, metrics
from .metrics import require

INVENTORY_V12 = 'ece2d3fc540e422ff264d5e758777b04408cec71a20ce5e5dd82dcf2e7c8d35b'
D_PREFLIGHT = '41869e0f65822181263beb9995e0f8c9abe7dc5d7a5eb23da5ece404929eadc1'
D_CONTROLS = '9f38c2fdf10f8aad9ccf485732baac9ac3c18c662869c9b283328c2d354807b1'
TIMES = ('graph_s','transfer_s','forward_s','backward_s','update_s','total_s')
ROLES = dict(train='T', validation='V', score_B='B', score_R='R', single='single',
             profile='profile', gradients='audit', regressions='audit')


def _hash(obj):
    blob = json.dumps(obj, sort_keys=True, separators=(',',':'), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(262144), b''):
            h.update(block)
    return h.hexdigest().upper()


def _rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def require_registry(registry):
    require(len(registry)==len({r['case_id'] for r in registry})==47 and
            _hash(registry)==INVENTORY_V12, 'E_registry_pin')


def _inventory(run, registry, inventory):
    require_registry(registry)
    require([r['case_id'] for r in inventory]==[r['case_id'] for r in registry], 'E_inventory_keys')
    observed = parse_junit(run/'pytest.xml',registry)
    for item,stored,original in zip(inventory,observed,registry,strict=True):
        actual = dict(item,elapsed_s=float(item['elapsed_s']),result=json.loads(item['result']))
        require(actual==stored and actual['status']=='passed' and math.isfinite(actual['elapsed_s'])
                and actual['elapsed_s']>=0, 'E_inventory_junit')
        result = actual['result']
        require(all(result[k]==original[k] for k in ('case_id','fixture','expected')) and
                result['actual']==original['expected'], 'E_inventory_result')


def _payload_events(log, purpose, docs, run):
    """Derive a multiset of required data reads without trusting the merged log."""
    src = docs[purpose]
    yield (purpose,'','manifest', run/f'data_{purpose}.json')
    def event(tag, kind):
        require(kind in src['allowed'][tag], 'E_access_capability')
        return purpose,tag,kind,dataset.DIST/'c06/payload'/tag/f'{kind}.npz'
    if purpose=='profile':
        pairs=src['pairs']
        sequence=[p[side] for p in pairs[:5] for side in ('healthy','damaged')]
        sequence.extend(sorted(dataset._tags(docs['V']['pairs']))*5)
        for tag in sequence:
            yield event(tag,'inputs')
            yield event(tag,'targets')
    elif purpose!='audit':
        for tag in src['allowed']:
            yield event(tag,'inputs')
            for _ in range(dict(T=201,V=200,B=6,R=6,single=1)[purpose]):
                yield event(tag,'targets')
    else:
        d,rev = dataset.D, dataset.REV
        def audit(kind,path):
            return log,path.parent.name,kind,path
        yield audit('manifest',d/'gate.json')
        yield audit('manifest',rev/'gate.json')
        yield audit('selection',run/'selection.json')
        selection = ctl.read_json(run/'selection.json')
        for arm in ('B0','B1'):
            for snap in (('best','last') if log=='gradients' else ('best',)):
                yield audit('weights',run/'weights'/arm/f"epoch{selection[arm][snap]:03d}.pt")
        if log=='gradients':
            source=rev/'tables/gradient_sources.csv'
            yield audit('manifest',d/'gradient_manifest.csv')
            yield audit('manifest',source)
            for row in _rows(source):
                tag=row['tag']
                yield audit('C06_gradient_reference',d/'states'/tag/'responses.npz')
                if float(row['d'])==0:
                    yield event(tag,'inputs')
                    yield audit('inputs',dataset.DIST/'models'/f'seat_{tag[1:3]}.json.gz')
                    for pt in (0,10):
                        yield audit('gradient_truth',d/'gradients'/f"direction{int(row['direction']):02d}"/f'point_{pt}.npz')
        else:
            yield audit('manifest',d/'regression_manifest.csv')
            core=[p for k in 'TVBR' for p in docs[k]['pairs'] if p['member_role']=='upper_chord'
                  and p['seat_id'] in ('seat_00','seat_13','seat_24')]
            for tag in dataset._tags(core):
                yield event(tag,'inputs')
                folder=d/'regression'/tag
                for name in ('nominal.json','transformation.json','physical.npz','permuted.npz','forces_N.npz'):
                    yield audit('inputs',folder/name)
                for name in ('responses.npz','channel_checks.csv'):
                    yield audit('regression_truth',folder/name)


def _access(run, c, merged, docs):
    require(bool(merged),'E_access_empty')
    root=ctl.ROOT
    linked={}
    def check_hash(row):
        path=row['path']
        if path not in linked:
            linked[path]=_sha(root/path)
        require(row['allowed']=='True' and linked[path]==row['sha256'], 'E_access_hash')
    preflight=_rows(run/'data_access_preflight.csv')
    require(_hash(sorted(preflight,key=repr))==D_PREFLIGHT, 'E_preflight_roster')
    for r in preflight:
        check_hash(r)
    require({p.name for p in (run/'access').glob('*.csv')}=={k+'.csv' for k in ROLES},'E_access_files')
    cursor=0
    for log,role in sorted(ROLES.items()):
        name=log+'.csv'
        items=_rows(run/'access'/name)
        expected=Counter((purpose,tag,kind,p.relative_to(root).as_posix())
                         for purpose,tag,kind,p in _payload_events(log,role,docs,run))
        require(Counter((r['purpose'],r['tag'],r['kind'],r['path']) for r in items)==expected,
                'E_access_coverage_'+log)
        require(items[0]['kind']=='manifest' and items[0]['purpose']==role, 'E_manifest_first')
        seen=set()
        for r in items:
            require(cursor<len(merged) and merged[cursor]==dict(log=name,**r), 'E_access_join')
            check_hash(r)
            if r['purpose']==role and r['kind'] in ('inputs','targets'):
                tag=r['tag']
                require(docs[role]['allowed'][tag][r['kind']]==r['sha256'],'E_access_payload_pin')
                if r['kind']=='inputs':
                    seen.add(tag)
                else:
                    require(tag in seen, 'E_access_before_input')
            cursor+=1
    require(cursor==len(merged) and Counter(x['purpose'] for x in merged)==c['access'],'E_access_totals')
    return dict(preflight_access=len(preflight),access_rows=cursor,access_partitions=len(ROLES),
                distinct_files=len(linked))


def _positive(x):
    return type(x) in (int,float) and math.isfinite(x) and x>0


def _timing(scale, rows):
    name=scale['scale']
    require(len(rows)==105,'E_profile_steps_'+name)
    for index,row in enumerate(rows,1):
        require(row['step']==str(index) and row['phase']==('warmup' if index<=5 else 'measured'),
                'E_profile_phase_'+name)
        require(all(math.isfinite(float(row[k])) and float(row[k])>=0 for k in TIMES+('loss',))
                and math.isclose(sum(float(row[k]) for k in TIMES[:-1]),float(row['total_s']),
                                 rel_tol=1e-12,abs_tol=1e-15), 'E_profile_nonfinite_'+name)
    for key in TIMES:
        total=sum(float(row[key]) for row in rows[5:])
        require(total==scale['step_sum_s'][key] and total/100==scale['step_mean_s'][key],
                'E_profile_timing_'+name)
    require(_positive(scale['wall_s']) and scale['wall_s']>=scale['step_sum_s']['total_s']
            and _positive(scale['validation_s']), 'E_profile_wall_'+name)


def _validation(name, rows, v, denominators):
    require(len(rows)==18 and len(v)==18,'E_profile_V_size')
    records=[]
    for row,p in zip(rows,v,strict=True):
        require(all(row[k]==str(val) for k,val in p.items()) and row['arm']=='B1' and
                row['epoch']=='100' and row['stage']=='profile_'+name and row['role']=='V' and
                row['source_step']=='1200' and row['copy_updates']=='105' and row['status']=='completed'
                and row['nonfinite']=='0','E_profile_V_key')
        data=dict(p)
        ref=denominators[metrics.pair_key(p)]
        for q in ('u','N'):
            require(row[q+'_strong']==ref[q+'_strong'] and row[q+'_delta']==ref[q+'_delta'] and
                    row[q+'_tau']==ref[q+'_tau'], 'E_profile_V_strength')
            for s in ('h','d'):
                key=f'{s}_{q}_'
                value=float(row[key+'rel'])
                den=float(row[key+'denom'])
                require(_positive(den) and den==max(float(row[key+'norm']),metrics.FLOOR[q]) and
                        value==float(row[key+'abs'])/den,'E_profile_V_rel')
                data[key+'rel']=value
            win=row[q+'_strong']=='True' and float(row[q+'_delta_abs'])<float(row[q+'_delta'])
            require(row[q+'_win']==str(win),'E_profile_V_winner')
        require(row['joint_win']==str(row['u_win']==row['N_win']=='True'),'E_profile_V_joint')
        records.append(data)
    return metrics.total_rel(records)[0]


def _profile(run,c,report,docs):
    require(report.get('passed') is True and report.get('unchanged') is True and
            report.get('arm')=='B1' and report.get('epoch')==100 and report.get('main_updates')==1200
            and report.get('batch_pairs')==1 and len(report.get('scales',[]))==5, 'E_profile_header')
    final=ctl.read_json(run/'final_state.json')['B1']
    master={k:final[k] for k in ('model','optimizer','normalization','rng')}
    require(report['digest_before']==report['digest_after']==master and
            ctl.read_json(run/'selection.json')['B1']['model_sha256']['100']==master['model'] and
            _sha(run/'weights/B1/final_optimizer.pt')==final['optimizer_file'] and
            _sha(run/'weights/final_rng.pt')==final['rng_file'],'E_profile_master')
    v=docs['V']['pairs']
    profile=docs['profile']['pairs']
    upper=[p for role in 'TVBR' for p in docs[role]['pairs'] if p['member_role']=='upper_chord']
    seats=[min((p for p in upper if p['scale']==f'S{i}'),key=lambda p:p['seat_id']) for i in range(1,6)]
    require(profile==seats+v,'E_profile_plan')
    den={metrics.pair_key(p):p for p in _rows(run/'frozen_denominators.csv') if p['group']=='core'}
    states={p['tag']:p for p in _rows(run/'data_provenance.csv')}
    scales=report['scales']
    for meta,pair in zip(scales,seats,strict=True):
        name=pair['scale']
        idx=int(pair['seat_id'][-2:])
        keys=[40,8,idx,1]
        ss=np.random.SeedSequence(20261213,spawn_key=keys)
        state=states[pair['healthy']]
        require(meta==ctl.read_json(run/'profile'/(name+'.json')) and
                all(meta[k]==pair[k] for k in ('scale','seat_id','member_id')) and
                meta['nodes']==int(state['n_nodes']) and meta['members']==int(state['n_members'])
                and meta['warmup']==5 and meta['measured']==100 and meta['validation_pairs']==18 and
                meta['master_before']==meta['master_after']==master and meta['unchanged'] is True and
                meta['spawn_key']==keys and meta['generator']=='PCG64' and
                meta['seed']==int(ss.generate_state(1)[0]),'E_profile_scale_'+name)
        for typ in ('allocated','reserved'):
            x=meta['peak_training_'+typ+'_MiB']
            y=meta['peak_'+typ+'_MiB']
            require(_positive(x) and _positive(y) and x<=y and x<=meta['peak_training_reserved_MiB']
                    and y<=meta['peak_reserved_MiB'], 'E_profile_memory_'+name)
        _timing(meta,_rows(run/'profile'/(name+'_steps.csv')))
        value=_validation(name,_rows(run/'profile'/(name+'_validation.csv')),v,den)
        require(value==meta['val_total_rel_L2'],'E_profile_validation_'+name)
    result=dict(scales=5,updates=525,measured=500,validation_pairs=90,unchanged=True)
    for k in ('peak_allocated_MiB','peak_reserved_MiB'):
        result[k]=max(r[k] for r in scales)
    require(ctl.read_json(run/'stages/profile.json')['stats']==result and
            all(c['profile'][k]==val for k,val in result.items()),'E_profile_summary')
    return result


def verify(run,c):
    run=Path(run).resolve()
    registry=ctl.read_json(run/'registered_tests.json')
    _inventory(run,registry,_rows(run/'test_inventory.csv'))
    require(c['tests_pass']==c['tests_expected']==47,'E_inventory_counts')
    require(_hash(sorted(_rows(run/'data_controls.csv'),key=repr))==D_CONTROLS,'E_data_controls')
    docs={purpose:ctl.read_json(run/f'data_{purpose}.json') for purpose in dataset.PURPOSES}
    for role,data in docs.items():
        require(data['purpose']==role and data['source_run']==dataset.REV.name and
                dataset._tags(data['pairs'])==set(data['allowed']), 'E_capability_'+role)
    access=_access(run,c,_rows(run/'feature_access.csv'),docs)
    profile=_profile(run,c,ctl.read_json(run/'gpu_cost_profile.json'),docs)
    return dict(tests=len(registry),registry_sha256=INVENTORY_V12,profile=profile,**access)


def _label_trial(run, observed, forbidden, reject):
    """No forward pass. The validation controller consumes a fixed synthetic output tape.

    Exercise Dataset permissions and prediction tokens on a six-parent V fixture, then
    replay both recorded 100-round V series through the real metric and selector.
    """
    from unittest.mock import patch
    import torch
    from . import development as dev
    from .run_sanity import plan_stream

    seed,_,batches=plan_stream()
    require(ctl.read_json(run/'batches.json')==dict(seed=seed,batches=batches), 'E_b1_batch')
    initial=ctl.read_json(run/'initialization.json')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net=dev.model.Net()
        weights=dev.digest(net.state_dict())
        optimizer=dev.digest(dev.optimizer(net).state_dict())
    require(initial['B0']==initial['B1'] and weights==initial['B0']['model'] and
            optimizer==initial['B0']['optimizer'], 'E_b1_initialization')

    # The fixture only replaces byte storage and the device. Dataset._get and
    # dev._evaluate use their production authorization, group and target ordering.
    x=dict(xyz_m=np.array([[0.,0,0],[2.,0,0],[0.,1.,1.]]),
           connectivity=np.array([[0,1],[1,2],[0,2]],dtype=np.int64),
           supports=np.array([[1,1,1],[0,1,1],[0,0,1]],dtype=bool),
           actual_force_N=np.arange(9,dtype=float).reshape(3,3),member_role=np.arange(3,dtype=np.int64),
           continuous_damage=np.zeros(3),**{k:np.repeat(v,3) for k,v in
           dict(E_Pa=206e9,nu=.3,density_kg_m3=7850.,outer_diameter_m=.159,wall_m=.006,area_m2=.002).items()})
    data=ctl.read_json(run/'data_V.json')
    ds=dataset.Dataset.__new__(dataset.Dataset)
    ds._purpose='V'
    ds._seen,ds._predicted,ds.log=set(),set(),[]
    ds._entries=data['allowed']
    ds.pairs=data['pairs']
    y=dict(u=np.array([0.1,0.2,0.3]),N=np.array([10.,20.,30.]))
    def memory(path,pin):
        tag=path.parent.name
        if tag in forbidden:
            raise ValueError('E_b1_forbidden_source')
        require(ds._entries[tag][path.stem]==pin,'E_b1_memory_scope')
        if path.stem=='inputs':
            return x|{'continuous_damage':np.array([0.,0.,0. if tag.endswith('_H') else .25])}
        return y if tag.endswith('_H') else {k:val*1.25 for k,val in y.items()}

    class Recorded:
        @staticmethod
        def eval():
            return None

        def __call__(self,graph):
            require(len(graph['counts'])==4 and not ds._predicted,'E_b1_before_output')
            return {'u':torch.arange(12,dtype=torch.float64)*.01,
                    'N':torch.arange(12,dtype=torch.float64)*5}

    def fixture(rows,kind):
        return rows|dict(B=forbidden['s03_H'], R=forbidden['s08_H'], truth=forbidden['ood']) if kind=='inputs' else rows

    cache={}
    prepare=dev.model.prepare
    with patch.object(dataset,'_frozen_bytes',memory),patch.object(dataset,'_arrays',fixture), \
         patch.object(dev.model,'prepare',lambda obj:prepare(obj,'cpu')):
        # B and R tag lookup must fail at the manifest, before the storage stub.
        if reject:
            for tag in ('s03_H','s08_H'):
                reject('B1_forbidden_'+tag, 'forbidden_state', lambda:ds.targets(tag))
            tag=ds.pairs[0]['healthy']
            reject('B1_no_inputs','prediction_before_input',lambda:ds.predicted([tag]))
            ds.inputs(tag)
            reject('B1_early_target','target_before_prediction',lambda:ds.targets(tag))
        points,summary=dev._evaluate(ds,'V',ds.pairs,Recorded(),'B1',1,'curve',cache,[],[])
        require(len(points)==18 and summary['parents']==6 and len(cache)==24 and not ds._predicted,
                'E_b1_fixture_count')
        if reject:
            reject('B1_reuse_target','target_before_prediction',lambda:ds.targets(tag))

    # Replay the full recorded validation curves with alternate forbidden metadata.
    scores={}
    selection=ctl.read_json(run/'selection.json')
    for arm,sequence in observed.items():
        curve={}
        for epoch,table in enumerate(sequence,1):
            rows=[r|dict(B=forbidden['s03_H'],R=forbidden['s08_H'],truth=forbidden['ood']) for r in table]
            score=metrics.score_summary(rows,ds.pairs)
            curve[epoch]=metrics.selectable(score)
        best=metrics.choose(curve)
        require(best==selection[arm]['best'] and curve[best]==selection[arm]['best_val'],
                'E_b1_selection')
        scores[arm]=(curve,best)
    return dev.digest(dict(features=cache,initial=weights,optimizer=optimizer,batches=batches,
                           observations=summary,all_scores_and_selection=scores))


def _v_rows(run):
    result={}
    for arm in ('B0','B1'):
        sequence=[]
        for epoch in range(1,101):
            table=_rows(run/'epochs/V'/arm/f'{epoch:03d}.csv')
            require(len(table)==18,'E_b1_v_observations')
            for row in table:
                require(row['arm']==arm and int(row['epoch'])==epoch and row['role']=='V','E_b1_v_identity')
                for k in ('u_strong','N_strong','u_win','N_win','dual','joint_win'):
                    require(row[k] in ('True','False'),'E_b1_flag')
                    row[k]=row[k]=='True'
                for q in ('u','N'):
                    for suffix in ('_delta_rel','_delta_abs'):
                        key=q+suffix
                        if row[key]!=metrics.NA:
                            row[key]=float(row[key])
                    for prefix in ('h_','d_'):
                        key=prefix+q+'_rel'
                        row[key]=float(row[key])
            sequence.append(table)
        result[arm]=sequence
    return result


def controls(run,c):
    """In-memory mutations only, no copied result tree, no new sample or model output."""
    run=Path(run).resolve()
    results={}
    def reject(case,reason,callback):
        try:
            callback()
        except ValueError as exc:
            require(str(exc)==reason,'wrong_rejection_'+case+':'+str(exc))
            results[case]=str(exc)
            return
        raise ValueError('escaped_'+case)
    reg=ctl.read_json(run/'registered_tests.json')
    inv=_rows(run/'test_inventory.csv')
    reject('A2_inventory_duplicate','E_inventory_keys',lambda:_inventory(run,reg,[inv[1],*inv[1:]]))
    reject('B1_registry_missing','E_registry_pin',lambda:require_registry(reg[:-1]))
    reject('B1_registry_reason','E_registry_pin',lambda:require_registry([reg[0]|dict(expected='bad'),*reg[1:]]))
    reject('A2_access_empty','E_access_empty',lambda:_access(run,c,[],{}))
    reject('A2_profile_empty','E_profile_header',lambda:_profile(run,c,{},{}))
    scale=ctl.read_json(run/'profile/S5.json')
    steps=_rows(run/'profile/S5_steps.csv')
    reject('A2_S5_empty','E_profile_steps_S5',lambda:_timing(scale,[]))
    reject('A2_S5_short','E_profile_steps_S5',lambda:_timing(scale,steps[:-1]))
    reject('A2_S5_nonfinite','E_profile_nonfinite_S5',
           lambda:_timing(scale,[*steps[:-1],steps[-1]|dict(loss='nan')]))
    observed=_v_rows(run)
    base=_label_trial(run,observed,{'s03_H':1.,'s08_H':2.,'ood':3.},reject)
    changed=_label_trial(run,observed,{'s03_H':-1e9,'s08_H':222.,'ood':-3.},None)
    require(base==changed, 'E_b1_forbidden_label_effect')
    results['B1_label_replacement']='equal:24_features+initial+optimizer+1200_batches+200_V+2_selections'
    return results
