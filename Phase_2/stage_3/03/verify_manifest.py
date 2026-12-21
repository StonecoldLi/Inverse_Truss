"""Verify local release and predecessor manifests without opening any held-out responses."""
from model03 import *
import re

def check_release():
    files=rows('manifest.csv')
    names={r['path'] for r in files}
    assert len(names)==len(files)
    assert {'arms.csv','far_bounds.csv','cost_probe.csv','batch_pairs.csv','learning.csv','paired_effects.csv',
            'distance_bins.csv','decision.md','RESULTS.md','D.json','validation.json','before_review/manifest.csv',
            'resource_review.csv','timing_ledger.csv','sample_trace.csv','paired_coverage.csv','pair_status.json',
            'effect_review.csv','review_tests.csv','resource_review.py','feedback03.py','pairs03.py'}<=names
    assert not list(R.rglob('*.part'))
    for r in files:
        path=R/r['path']
        assert path.resolve().is_relative_to(R) and path.stat().st_size==int(r['bytes']) and sha(path)==r['sha256'],r
    old='before_review/manifest.csv'
    assert sha(old)=='36cd5a3f3a1e560fe4ca3f8029260b2377c61d6c779e7147035f055a0ddad7df'
    archived={'score03.py','probe03.py','fit03.py','effects03.py','verify_manifest.py','RESULTS.md','decision.md'}
    prior=rows(old)
    assert len(prior)==449
    for r in prior:
        name=r['path']
        src='before_review/'+name if name in archived else name
        assert name in names and src in names and sha(src)==r['sha256'] and (R/src).stat().st_size==int(r['bytes']),name
    for name in ('decision.md','RESULTS.md'):
        for link in re.findall(r'\]\(([^)]+)\)',(R/name).read_text(encoding='utf-8-sig')):
            assert (R/link).exists(),link
    assert sha(S/'02/evidence.sha256')==read('validation.json')['view_sha']
    assert sha(OLD/'plan.json')==read('preflight.json')['plan_sha']
    assert read('D.json')['fixed_intersection']==4500
    assert len(rows('far_bounds.csv'))==450 and len(rows('learning.csv'))==2400
    assert len(rows('runs.csv'))==12 and len(rows('healthy_slots.csv'))==6500
    assert len(rows('distance_bins.csv'))==17496
    assert len(rows('condition_B.csv'))==9
    assert len(rows('physics_audit.csv'))==216
    assert len(rows('bound_check.csv'))==5400
    assert len(rows('D.csv'))==4
    assert read('coverage.json')['failures']==[]
    status=read('pair_status.json')
    assert status['gate']=='complete' and status['valid']==status['planned']==58320 and not status['failures']
    assert status['fixed_evaluation_intersection']==status['fixed_plan']==4500
    pairs=rows('paired_coverage.csv')
    assert len(pairs)==504 and sum(int(r['planned']) for r in pairs)==58320
    assert all(r['planned']==r['valid']==r['common'] and r['new_vs_B00']=='0' for r in pairs)
    probes=rows('resource_review.csv')
    assert len(probes)==24 and {(v['tag'],v['arm'],int(v['micro'])) for v in probes}==set(product(sample,A,(4,16)))
    for v in probes:
        raw=read('resource_rows/{tag}_{arm}_{micro}.json'.format(**v))
        assert {k:str(x) for k,x in raw.items()}==v and raw['updates']==0 and raw['effective']==16
        assert raw['peak_host_MiB']>=raw['pre_peak_MiB']
    tests=rows('review_tests.csv')
    assert len(tests)==15 and all(r['result']=='pass' for r in tests)
    effects=rows('effect_review.csv')
    assert len(effects)==4 and all(abs(float(r['logged'])-float(r['recomputed']))<1e-12 for r in effects)
    assert all(r['parallel_pool_wall_s']=='' and r['pool_status']=='not_recorded' for r in rows('timing_ledger.csv'))
    assert {r['tag'] for r in rows('sample_trace.csv') if r['actual_fit']=='1'}=={'train_C1_S3_10'}
    print('verified',len(files),'files,',sum(int(r['bytes']) for r in files),'bytes, including all 449 historical entries. No held responses.')
if __name__=='__main__':check_release()

