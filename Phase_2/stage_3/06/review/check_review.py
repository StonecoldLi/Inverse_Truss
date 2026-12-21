"""Verify all historical receipts, recompute this review, and check sealed report files."""
import csv, gzip, hashlib, io, json, re, subprocess, sys
from collections import Counter
from pathlib import Path

assert __debug__, 'Run without -O'
H=Path(__file__).resolve().parent
R=H.parent
PINS={
 'A':'72e144f95c925dd66e75acb9a2b7d4880a8d99ca42de49ae8ac19c31f6a788c6',
 'B':'6e6dd65ef60af3c785fc41747bed4bd78df2aa74cba65f32fcaae94e59dedd55',
 '062':'32959c6a4aff7e01f2b7a3b9381731ee7dee7a8c4f51f084f281290bbfaa4288',
 '063':'8caa254ec1d9df34f228384d8065faabfc0b5789ed18fc92b84d8e3e1f4583eb',
 'balance_062':'ca077f0a6bb71deed7a0d2b68f03d233e1fca70e780bf61f3dfab8e536074c50'}
def rows(p):
    with (H/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p,n=None):
    with p.open('rb') as src:
        return hashlib.sha256(src.read() if n is None else src.read(n)).hexdigest()
def check_manifest(p):
    items=rows(p)
    assert len(items)==len({r['path'] for r in items})
    for row in items:
        f=R/row['path'];n=int(row['bytes'])
        assert f.is_file() and (f.stat().st_size==n or (f==R/'RESULTS.md' and f.stat().st_size>n)),f
        assert sha(f,n)==row['sha256'],f
    print(p.name,len(items),'verified',flush=True)
def old():
    for label,digest in PINS.items():
        p=R/f'manifest_{label}.csv'
        assert sha(p)==digest
        check_manifest(p)
    report=json.loads((H/'EXPERIMENT_AUDIT.json').read_bytes())
    for name,ref in report['audited_input_hashes'].items():
        assert 'sha256:'+sha(R/name,report['results_prefix_bytes'] if name=='RESULTS.md' else None)==ref,name
def sign_sets():
    # Independent path: no dependence on row order or review table joins.
    tables=[]
    for m,d in [('hard','hard_B'),('potential','energy_062')]:
        data={}
        paths=sorted((R/d/'evaluation/fields/large_inner').glob('*/*_critical.csv.gz'))
        assert len(paths)==36
        for p in paths:
            with gzip.open(p,'rt',encoding='utf-8-sig',newline='') as f:
                for a in csv.DictReader(f):
                    k=tuple(a[j] for j in ('tag','key','seed','member_id'))
                    assert k not in data and a['method']==m and a['valid']=='1'
                    data[k]=(float(a['FE_N']),float(a['pred_N']))
        tables.append(data)
    a,b=tables
    assert a.keys()==b.keys() and len(a)==21876
    assert all(a[k][0]==b[k][0] and 0 not in (*a[k],*b[k]) for k in a)
    x,y=({k for k,(t,p) in tab.items() if (t<0)!=(p<0)} for tab in tables)
    assert (len(x&y),len(y-x),len(x-y),len(a)-len(x|y))==(2515,188,232,18941)
    detail=[r for r in rows('critical_transitions.csv') if r['method']=='potential' and r['group']=='large_inner']
    assert len(detail)==len(x^y)
    for label,keys in [('added',y-x),('corrected',x-y)]:
        assert keys=={tuple(r[j] for j in ('tag','key','seed','member_id')) for r in detail if r['transition']==label}
        print(label,len(keys),dict(sorted(Counter(k[2] for k in keys).items())))
    print('Smallest absolute prediction on transition rows, N',min(min(abs(a[k][1]),abs(b[k][1])) for k in x^y))
def claims():
    loads=rows('arithmetic_by_load.csv')
    assert len(loads)==930 and sum(int(r['E_bound_above_2pct']) for r in loads)==922
    assert sum(int(r['excludes_joint_2pct']) for r in loads)==930
    assert all(r['incompatible']=='1' for r in rows('arithmetic_D.csv'))
    checks=rows('arithmetic_checks.csv')
    assert all(r['violations']=='0' for r in checks) and sum(int(r['keys']) for r in checks)==2790+1980*3
    assert len(rows('critical_keys.csv'))==1980
    assert [int(r['flips']) for r in rows('critical_summary.csv') if r['group']=='ID_inner']==[0,1420,628,629,416]
    f,=[r for r in rows('energy_signs.csv') if r['stage']=='formal' and r['seed']=='all']
    assert [int(f[k]) for k in ('steps','pi_J_negative','pi_scaled_negative','opposite_signs','total_negative')]==[60000,59727,59772,57,0]
    assert len(rows('energy_sign_steps.csv'))==87
    assert Counter(r['group'] for r in rows('energy_counterexamples.csv'))==dict(ID_inner=54,dev_template=459,large_inner=29)
    for p in (R/'README.md',R/'method_A_addendum.md',R/'RESULTS.md',H/'EXPERIMENT_AUDIT.md'):
        text=p.read_text(encoding='utf-8-sig')
        if p.name=='RESULTS.md':text=text[text.index('## 06.1A/B 与 06.2 核心'):]
        for dest in re.findall(r'\]\(([^)]+)\)',text):
            path,_,line=dest.partition('#L')
            assert (p.parent/path).exists(),dest
            if line:
                assert int(line)<=len((p.parent/path).read_text(encoding='utf-8-sig').splitlines()),dest
def main():
    assert sys.argv[1:] in ([],['seal'])
    old()
    mf=R/'manifest_review.csv'
    if not sys.argv[1:]:check_manifest(mf)
    for s in ('arithmetic_review.py','energy_review.py','critical_review.py'):
        subprocess.run([sys.executable,'-B',str(H/s)],cwd=R,check=True)
    sign_sets();claims()
    if sys.argv[1:]==['seal']:
        files=[R/'RESULTS.md',R/'README.md',R/'method_A_addendum.md']
        files+=sorted(p for p in H.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        assert not any(p.suffix in ('.part','.tmp') for p in files)
        buff=io.StringIO()
        writer=csv.writer(buff,lineterminator='\n')
        writer.writerow(['path','bytes','sha256'])
        for p in files:writer.writerow([p.relative_to(R).as_posix(),p.stat().st_size,sha(p)])
        with mf.open('xb') as f:f.write(buff.getvalue().encode('utf-8-sig'))
    check_manifest(mf)
    print('All review checks passed',sha(mf))
if __name__=='__main__':main()

