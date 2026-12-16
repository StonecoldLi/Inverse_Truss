"""Check the historical software overlap, then inventory possible MS1 material by name."""
from collections import Counter
from itertools import product
import os
from pathlib import Path
from sources import PHASE1, ROOT, group, meta, records, report, require, same, table, unique


def mapdl():
    ledger, summary, by_batch = [], {}, {}
    cells = records('04/tables/2-2.csv')
    require(len(unique(cells, 'family', 'scale')) == 15, '2-2 cells')
    modal = records('02/apdl/modal_segments.csv')
    require(len(modal) == 4 and {r['mode'] for r in modal} == set('HMAG')
            and all(r['passed'] == 'True' and r['tag'] == 'dev_C1_S5_01' for r in modal), 'modal scope')
    for batch, path, starts, steps in [('02', '02/apdl', 13, 96), ('04', '04/mapdl', 24, 372),
                                       ('04_review', '04/review/mapdl', 6, 11)]:
        jobs = records(path+'/jobs.csv')
        channels = records(path+'/channels.csv')
        if batch == '02':
            channels += records(path+'/native.csv')
        job = unique(jobs, 'run')
        require(len(job) == starts and sum(int(r.get('steps', r.get('n'))) for r in jobs) == steps,
                batch+' starts/steps')
        for r in channels:
            j = job[(r['run'],)]
            require(j['tag'] == r['tag'] and r['tag'].startswith('dev_'), 'MAPDL roster')
            r['state'] = j.get('variant', j['mode'])
            require(r['state'] == r.get('variant', r.get('mode')), 'state')
            r['q'] = 'native_N' if r['check'] == 'cross_native' else r['channel']
            require(r['check'] in ('cross', 'cross_native') and float(r['limit']) == 1e-6
                    and r['passed'] == 'True' and int(r['nonfinite_count']) == 0
                    and float(r['rel']) <= 1e-6, 'cross channel')
        unique(channels, 'run', 'load_id', 'q')
        qset = {'u', 'N', 'R', 'native_N'}
        require(Counter(r['q'] for r in channels) == {q: steps for q in qset}, 'channel scope')
        for (run,), run_rows in group(channels, 'run').items():
            j = job[run,]
            require(len(run_rows) == 4*int(j.get('steps', j.get('n')))
                    and all({r['q'] for r in z} == qset for z in group(run_rows, 'load_id').values()),
                    ('load mismatch', run))
            if batch == '02' and j['mode'] != 'H':
                require(j['tag'] == 'dev_C1_S5_01' and j['member_id'] == '2934', 'damage scope')
        tags = by_batch[batch] = {r['tag'] for r in jobs}
        for (tag, state), v in sorted(group(channels, 'tag', 'state').items()):
            j = job[v[0]['run'],]
            ledger.append(dict(batch=batch, tag=tag, family=tag.split('_')[1], scale=tag.split('_')[2],
                               bars=j.get('bars', j.get('rods')), variant=state, member=j.get('member_id'),
                               d=j.get('d'), starts=len({r['run'] for r in v}), steps=len(v)//4,
                               loads='|'.join(sorted({r['load_id'] for r in v})), main_pass=3*len(v)//4,
                               native_pass=len(v)//4, modal_segments=int(j.get('modal') == 'True'),
                               **{'max_rel_'+q: max(float(r['rel']) for r in v if r['q'] == q)
                                  for q in ['u', 'N', 'R', 'native_N']}))
        summary[batch] = dict(parents=len(tags), starts=starts, steps=steps, main_pass=3*steps,
                              native_pass=steps, main_max=max(float(r['rel']) for r in channels
                                                             if r['check'] == 'cross'),
                              native_max=max(float(r['rel']) for r in channels if r['check'] == 'cross_native'))
    for b in ('02', '04'):
        require(by_batch[b] == {c['MAPDL'+b] for c in cells if c['MAPDL'+b]}, '2-2 source')
    old = by_batch['02'] | by_batch['04']
    new = by_batch['04_review']
    require(len(old) == 12 and len(old | new) == 15 and
            {tuple(t.split('_')[1:3]) for t in old | new} ==
            set(product(('C1','C2','F1'), ('S1','S2','S3','S4','S5'))), '15 cells')
    require(all(int(c['APDL_test']) == int(c['MST']) == 0 for c in cells), 'test overlap')
    summary['overlap'] = dict(original_parents=len(old), combined_parents=len(old | new),
                              shared=sorted(by_batch['02'] & by_batch['04']), additional=sorted(new),
                              test_parents=0, modal_parents=1, modal_segments=len(modal),
                              max_frequency_rel=max(float(r['max_freq_rel']) for r in modal))
    diag = [r for r in records('02/apdl/superposition.csv') if r['check'] == 'native_storage_diagnostic']
    require(len(diag) == 10 and all(r['passed'] == 'False' and float(r['limit']) == 1e-12 for r in diag),
            'native diagnostic')
    summary['native_superposition_02'] = dict(failed=len(diag), max_rel=max(float(r['rel']) for r in diag))
    table('mapdl', ledger)
    return summary


def inventory():
    # Do not infer provenance from extensions. Classify only explicitly identified historical fixtures.
    base = PHASE1.relative_to(ROOT).as_posix()+'/'
    samples = 'Phase_1/MST_ref_data_v2/'
    known = {samples+x+'/model.grd': 'v2_parametric' for x in ('01_gable_grid','02_l_saddle','03_box_truss')}
    known[samples+'_verification/02_pre_solve_autosave.grd'] = 'pre_solve_backup'
    known[base+'_batch_preflight/model.grd'] = 'synthetic_625'
    known[base+'_mst_settings_probe/03_box_truss_probe.grd'] = 'settings_probe'
    for sub in ('preflight_regression','review_cases'):
        known[base+'_pytest_tmp/'+sub+'/test_grd_unknown_basic_tag_is_0/unknown_basic_tag.grd'] = 'test_fixture'
    excluded = {'Phase_2/stage_2/02/sealed', 'Phase_2/stage_2/02/learning',
                *('Phase_2/stage_2/04/'+d for d in ('predictions','directions','inputs','probe','bars'))}
    def error(exc):
        raise exc
    found = []
    for root, dirs, files in os.walk(ROOT, onerror=error, followlinks=False):
        rel = Path(root).relative_to(ROOT)
        dirs[:] = [d for d in dirs if d.lower() not in ('.git', 'sealed') and (rel/d).as_posix() not in excluded]
        for name in files:
            low = name.lower()
            if not (low.endswith('.grd') or low in ('model.log','input.log','load_combinations.txt','export_meta.json')):
                continue
            path = (rel/name).as_posix()
            if low.endswith('.grd'):
                kind = known.get(path, 'review_required')
            else:
                kind = 'historical_sidecar' if path.startswith((base, samples)) else 'review_required'
            found.append(dict(path=path, classification=kind))
    table('mst_inventory', sorted(found, key=lambda r: r['path']))
    new = [r['path'] for r in found if r['classification'] == 'review_required']
    require(not new, ('Unclassified files. Recheck MS1 before updating historical evidence', new))
    require({r['path'] for r in found if r['path'].lower().endswith('.grd')} == set(known), 'GRD inventory changed')
    return dict(grd=len(known), classification=Counter(known.values()), excluded=sorted(excluded),
                excluded_names=['.git','sealed'], unclassified=new)


def engineering():
    domain = records('04/tables/D_external.csv')
    require({r['domain'] for r in domain} == {'MST','F2','C3'} and
            all(int(r['verified_parents']) == 0 and not r['E'] for r in domain), 'external scope')
    v2 = meta(PHASE1 / 'metrics.json')
    grid = meta(PHASE1 / '_batch_preflight/metrics.json')
    require(v2['selected'] == ['02_l_saddle','03_box_truss'] and v2['gate']['numerical_pass_high_precision']
            and grid['numerical_gate'] and grid['dataset_role'] == 'synthetic_export_preflight'
            and grid['paired_case'] == 'C7' and len(grid['statistics_by_case']) == 28, 'MST sample scope')
    mst = {k: grid[k] for k in ('dataset_role','node_count','member_count','basic_case_count','combination_count',
           'paired_case','combination_native_displacement_count','combination_native_displacement_exceedances',
           'native_reactions','MST_GRD_and_reconstructed_vs_python')}
    mst['C7_mst_vs_apdl_max_abs'] = {q: v['max_abs'] for q,v in grid['C7_APDL_pair_statistics']['mst_vs_apdl'].items()}
    report('engineering', dict(mapdl=mapdl(), external=domain, inventory=inventory(),
                               phase1_v2=dict(selected=v2['selected'], gate=v2['gate']), grid625=mst))
