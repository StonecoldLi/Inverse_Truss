"""Read-only by default. Recount planned keys, channels, failures and batches independently."""
from kernels063 import *
from collections import Counter,defaultdict
import hashlib,re
def close(a,c):
    assert np.isclose(float(a),float(c),atol=2e-13,rtol=1e-11),(a,c)
def check_inputs():
    gate()
    d=js(P/'inputs_gate.json')
    assert d['counts']==dict(input_manifest=7,basis_checks=56,combo_checks=210,input_tests=35,input_prep=7)
    assert sha(ST.parent/'stage_2/02/coefficients.csv')==d['coefficients_sha']
    assert len({r['parent'] for r in read(P/'input_manifest.csv')})==7
    for name in ['basis_checks','combo_checks','input_tests']:
        assert all(r['passed']=='1' for r in read(P/(name+'.csv')))
    for r in read(P/'deploy.csv'):
        m,s=r['method'],r['seed']
        assert sha(ROOT/r['weights'])==r['sha256'] and sha(deploy(m,s))==r['deploy_sha']
        assert r['step']=='20000' and r['index0']=='199' and r['distribution']=='S' and r['slots']=='H+'
        z=b.load(deploy(m,s))
        assert list(z)==[f'w{i}' for i in (range(9) if m=='direct' else (0,1,2,5,6))]
        with np.load(ROOT/r['weights'],allow_pickle=False) as disk:
            assert all(np.array_equal(a,disk[q][199]) for q,a in z.items())
    for tag in tags:
        dr=P/'inputs'/tag
        allf=b.load(dr/'all.npz')['F']
        assert np.array_equal(allf[5:6],b.load(dr/'c06.npz')['F'])
        pure=b.load(dr/'basis.npz')
        assert set(pure)=={'F','C'} and pure['C'].shape==(30,8)
        np.testing.assert_allclose(pure['C']@pure['F'],allf,atol=1e-8,rtol=0.)
        assert set(b.load(dr/'geom.npz'))==set('xyz_m connectivity member_role length_m E_Pa area_m2 fixed free node_ids member_ids'.split())
def check_predictions():
    out=P/'accuracy'
    report=js(out/'checks.json')
    assert report['passed'] and report['failed']==[] and report['script_sha']==sha(P/'score063.py')
    assert all(v<=1e-10 for v in report['maxima'].values())
    rows=read(out/'cases.csv')
    key=('tag','method','seed','work','route','key')
    marked={tuple(r[k] for k in key):r for r in rows}
    assert len(marked)==len(rows)==4340
    assert all(r['valid']==r['common']=='1' and r['new_fail_vs_lu']=='0' for r in rows)
    checks=read(P/'prediction_checks.csv')
    assert len(checks)==280 and len({tuple(r[k] for k in key[:-1]) for r in checks})==280
    assert all(max(float(r[k] or 0) for k in ['route_rel','old_code_rel','endpoint_rel','lu_residual'])<=1e-10 for r in checks)
    for tag in tags:
        truth=b.dev.targets(tag,templates)
        for r in [a for a in checks if a['tag']==tag]:
            m,s,w,rt=(r[k] for k in key[1:5])
            assert m in methods and int(s) in ((0,) if m=='lu' else seeds) and rt in routes and w in works
            path=P/f'pred/{tag}/{m}_{s}_{w}_{rt}.npz'
            assert sha(path)==r['sha256']
            pred=b.load(path)
            assert set(pred)==set(Q)
            for q in Q:assert b.digest(pred[q])==r[q+'_digest']
            for ix,j in enumerate(range(30) if w=='all' else [5]):
                item=marked[tag,m,s,w,rt,templates[j]]
                errors=[];hits=[]
                for q,floor in zip(Q,floors):
                    t=truth[q][j]
                    size=norm(t)
                    residual=norm(pred[q][ix]-t)
                    e=residual/max(size,floor)
                    errors.append(e)
                    close(item[q],e)
                    h2=size>floor and e<=.02
                    denom=norm(t-t.mean())
                    assert denom>0
                    h99=1-(residual/denom)**2>=.99
                    assert int(item[q+'_near'])==int(size<=floor)
                    assert int(item[q+'_hit2'])==h2 and int(item[q+'_hit99'])==h99
                    hits.append(h2 and h99)
                close(item['E'],sum(errors)/3)
                assert int(item['all_joint'])==all(hits)
    for r in read(out/'summary.csv'):
        part=[a for a in rows if all(a[k]==r[k] for k in ('work','route','method')) and r['seed'] in ('mean',a['seed'])]
        assert int(r['common'])==len(part)==int(r['planned'])==int(r['valid'])
        assert int(r['all_joint'])==sum(int(a['all_joint']) for a in part)
        for k in ['E',*Q,'equil']:
            close(r[k+'_mean'],np.mean([float(a[k]) for a in part]))
    assert len(read(out/'envelopes.csv'))==280
    print('7 parents, 210 distinct graph-load pairs, 280 files, 4340 case rows, 0 new failures.')
def check_time():
    for f,c in js(P/'device.json')['files'].items():assert sha(P/f)==c
    rows=read('timing.csv')
    assert rows==[r for tag in tags for r in read(P/f'logs/{tag}.csv')]
    assert Counter(r['phase'] for r in rows)==dict(first=224,warmup=1120,timed=4480)
    assert sum(int(r['factorizations']) for r in rows)==756
    cells=defaultdict(list)
    key=lambda r:tuple(r[k] for k in ('tag','method','work','route','cache'))
    for r in rows:
        tag,m,w,rt,mode=key(r)
        assert r['identical']==r['success']=='1'
        assert int(r['factorizations'])==int(m=='lu' and (mode=='cold' or r['phase']=='first'))
        assert int(r['rhs'])==(8 if rt=='basis' else (1 if w=='c06' else 30))
        assert int(r['responses'])==(1 if w=='c06' else 30)
        cells[key(r)].append(r)
    assert set(cells)==set(product(tags,methods,works,routes,('cold','fixed')))
    assert len(read(P/'timing_summary.csv'))==len(cells)
    for r in read(P/'timing_summary.csv'):
        part=cells[key(r)]
        assert len(part)==26 and [a['phase'] for a in part]==['first']+['warmup']*5+['timed']*20
        vals=[float(a['e2e_ms']) for a in part[-20:]]
        close(r['first_ms'],part[0]['e2e_ms'])
        for col,f in [('mean_ms',np.mean),('median_ms',np.median),('p95_ms',lambda v:np.percentile(v,95))]:
            close(r[col],f(vals))
    for r in read(P/'amortization.csv'):
        part=cells[key(r)]
        n=int(r['requests'])
        close(r['online_ms_per_request'],(float(part[0]['e2e_ms'])+(n-1)*np.mean([float(a['e2e_ms']) for a in part[-20:]]))/n)
    print('224 timing cells, 4480 measured requests, 756 recorded LU factorizations including first/warmups.')
def seal(record):
    result=ROOT/'RESULTS.md'
    old=read('manifest_062.csv')[0]
    assert old['path']==result.name and hashlib.sha256(result.read_bytes()[:int(old['bytes'])]).hexdigest()==old['sha256']
    for file in (result,ROOT/'accuracy_cost.md'):
        content=file.read_text(encoding='utf-8-sig')
        assert '## 06.3' in content or file.name=='accuracy_cost.md'
        for name in re.findall(r'\]\(([^)]+)\)',content):
            assert (ROOT/name.split('#')[0]).exists(),name
    files=[result,ROOT/'accuracy_cost.md',ROOT/'timing.csv']+sorted(p for p in P.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    assert all(p.suffix not in ['.tmp','.part'] for p in files)
    mf=ROOT/'manifest_063.csv'
    if record:table(mf,[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files])
    for r,p in zip(read(mf),files,strict=True):
        assert r['path']==p.relative_to(ROOT).as_posix()
        buf=p.read_bytes()
        if p==result:buf=buf[:int(r['bytes'])]
        assert len(buf)==int(r['bytes']) and hashlib.sha256(buf).hexdigest()==r['sha256']
    print('06.3 manifest verified',len(files),sha(mf))
if __name__=='__main__':
    assert sys.argv[1:] in ([],['check'],['seal'])
    check_inputs();check_predictions();check_time()
    if sys.argv[1:]!=['check']:seal(sys.argv[1:]==['seal'])

