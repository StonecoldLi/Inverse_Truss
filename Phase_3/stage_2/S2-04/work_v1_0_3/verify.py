"""Read-only integrity and result checks for the S2-04 execution addendum."""
import csv, hashlib, json, math, re, sys
from pathlib import Path
W = Path(__file__).resolve().parent
S = W.parent
R = W.parents[3]
PINS = {
    'work': (995, 'b5ea3cd44b9552c074e1aaab02936c8c10d696ec182cd5522267287756b0c5ad'),
    'work_v1_0_2': (154, '0467139b2faf6e0b2e9ca60586e76edfe06c990b44ae7f86ea985f216753a4ad')}
DECISION = '532cda257c33fe90ebcca4ab7c45fbfed1bff77c687229c5650c3b400e473d7e'
PHASES = ('pilot','effects','diff','check')

def check(value, name):
    if not value:
        raise ValueError(str(name))

def safe(base, rel):
    check(rel and all(k not in rel.lower() for k in ('..', ':', '\\', 'lock', 'sealed', 'reserved', '终测', '预留', '封存')), rel)
    p = base / rel
    check(p.is_relative_to(base) and p.resolve()==p and p.is_file(), rel)
    return p

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def obj(p):
    return json.loads(p.read_bytes())

def archive(base, pin=None):
    idx = safe(base, 'manifest.csv')
    h = sha(idx)
    if pin:
        check(h==pin[1], idx)
    docs = rows(idx)
    if pin:
        check(len(docs)==pin[0], idx)
    hashes = {idx:h}
    for d in docs:
        p = safe(base, d['file'])
        check(p not in hashes and p.stat().st_size==int(d['bytes']) and sha(p)==d['sha256'], p)
        hashes[p]=d['sha256']
    return hashes

def evidence():
    a = rows(S/'work_v1_0_2'/'recovery.csv')
    check(len(a)==17160, 'methods')
    check(sum(q['a0_status']=='empty' for q in a)==40,'empty')
    for k,n,m in [('d_hat_in_ci',3948,5713),('a0_truth_covered',4339,4371)]:
        z=[q for q in a if q[k]!='']
        check(len(z)==m and sum(int(q[k]) for q in z)==n,k)
        # Near a boundary only exact physical saturation is admissible for this archive.
        for q in z:
            v=float(q['d_hat' if k=='d_hat_in_ci' else 'd'])
            for bound in ('lo','hi'):
                x=float(q[bound])
                if abs(v-x)<=1e-12:
                    check(bound=='hi' and x==.8 and q['a0_at_cap']=='1' and v<=x,'edge')
    z=obj(W/'version_check.json')
    check(z['intervals']['changes']==601 and z['intervals']['max_backend_gap']<=1e-12, 'endpoints')
    check(z['limit']['cases']==336 and z['limit']['n_intervals']==32 and z['limit']['max_ci_gap']<=1e-12, 'limit')
    c=obj(W/'crosscheck.json')
    check(c['all_comparisons']==13200 and c['max_identity_error']<1e-12 and c['original_pair_checks']['reused_comparisons']==48,'identity')
    cases=[q for q in rows(W/'switch_cases.csv') if (q['scope'],q['reference'],q['target'])==('primary','physics5','0a-P5')]
    lost=[q for q in cases if q['cell']=='omitted_alarm']
    check(len(cases)==360 and len(lost)==21 and sum(int(q['switched']) for q in cases)==22,'primary')
    check(all(q['member'] not in q['pool'].split('|') for q in rows(W/'opportunities.csv') if q['scope']=='primary' and q['cell']=='omitted_alarm'),'pool')
    for q in lost:
        check(math.isclose(float(q['target_at_target'])-float(q['ref_at_ref']),float(q['delta_L1']),rel_tol=0,abs_tol=1e-12),'wrong amplitude')
    part=math.fsum(float(q['delta_L1']) for q in lost)/math.fsum(float(q['delta_L1']) for q in cases)
    check(round(part*100,2)==92.87,'ratio')
    return part

def main():
    check(sys.flags.isolated and sys.dont_write_bytecode, 'use python -I -B verify.py')
    files=archive(W)
    own=set(files)
    check(own=={p for p in W.rglob('*') if p.is_file()},'addendum inventory')
    check(sum(p.stat().st_size for p in own)<256*2**20,'disk')
    for base,pin in PINS.items():
        files.update(archive(S/base,pin))
    key=safe(S,'key/decision.md')
    check(sha(key)==DECISION,key)
    files[key]=DECISION
    for phase in PHASES:
        p=W/'logs'/(phase+'.json')
        x=obj(p)
        check(x['phase']==phase and x['ok'] and not x['error'] and x['seconds']<900 and x['peak_mib']<3072,p)
        for k in ('before','after'):
            check(any(q['user_api']=='blas' for q in x[k]) and all(q['num_threads']==1 for q in x[k]),(p,k))
        for name,h in x['inputs'].items():
            check(files.get(R/name)==h, name)
        for name,h in x['outputs'].items():
            check(W/name in own and files[W/name]==h, name)
        log=p.with_suffix('.csv')
        check(sha(log)==x['access_sha'],log)
        seen=set()
        for q in rows(log):
            f=R/q['path']
            check(q['allowed']=='1' and int(q['n'])>0 and q['action'] in ('r','w'),q)
            if q['action']=='w':
                check(f in own and f.relative_to(W).as_posix() in x['outputs'],q)
            else:
                check(q['path'] in x['inputs'],q)
            seen.add((q['action'],f))
        expected={('r',R/k) for k in x['inputs']} | {('w',W/k) for k in x['outputs']}
        check(seen==expected,phase)
    for name in ('README.md','reproduction.md'):
        for href in re.findall(r'\]\(([^)]+)\)',(W/name).read_text(encoding='utf-8')):
            check((W/href).resolve() in files,href)
    pct=evidence()*100
    print(f'PASS | 1.0.3 files {len(own)} | prior entries 995 + 154 | K2-04 unchanged | 4 phases | missed and alarmed {pct:.4f}%')

if __name__=='__main__':
    main()
