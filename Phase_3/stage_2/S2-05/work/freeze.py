def main():
    modules='worker.py router.py synth.py grant.py meters.py optical.py local.py nodekern.py grade.py'.split()
    params='config.json nominal.npz boxes.npz cuts.csv optical_cuts.csv visibility.csv optical_mask.csv plan.md'.split()
    for k in modules:compile(get(k),k,'exec')
    assert all(v['revoked']=='0' for v in rows('null_check.csv'))
    dump('frozen.json',dict(at=now(),rules={k:sha(get(k)) for k in modules+params},version='S2-05/1.0.0'))
