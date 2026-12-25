"""Read-only consistency audit. --seal creates the new version's index once."""
import sys,hashlib,csv,io,json,re,math
from pathlib import Path
W=Path(__file__).resolve().parent
ROOT=W.parents[4]
NAMES="""README.md access.csv checks.json crossings.csv curves.md curves.png curves.py curves.svg
evaluate.py failures.csv interface_check.py moments.csv moments.py plan.md policy.md probe_packet.json
probes.csv render.py review_pairs.csv risk_curve.csv run.json run.py sources.csv verify.py""".split()
def need(ok,msg):
    if not ok:raise ValueError(msg)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def tab(name):
    with (W/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    need(not any(None in row or None in row.values() for row in rows),name)
    return rows

def inspect():
    need(len(set(NAMES))==len(NAMES)==24,'names')
    inputs=tab('sources')
    events=tab('access')
    need(len(inputs)==len(events)==38,'inventory')
    allowed={W/n for n in NAMES+['delivery.sha256']}
    for i,row in enumerate(inputs):
        need(events[i].pop('at') and row==events[i] and row['decision']=='allow','access record')
        path=ROOT/row['path']
        need(path.is_relative_to(ROOT/'Phase_3/stage_3') and '..' not in path.parts,'root')
        need(digest(path)==row['sha256'] and path.stat().st_size==int(row['bytes']),row['path'])
        allowed.add(path)
    for doc in [s for s in NAMES if s.endswith('.md')]:
        for path in re.findall(r'\]\(([^)]+)\)',(W/doc).read_text(encoding='utf8')):
            p=(W/path.split('#')[0]).resolve()
            need(p in allowed and (p.name=='delivery.sha256' or p.is_file()),(doc,path))
    run=json.loads((W/'run.json').read_bytes())
    for item in [run,run['synthetic']]:
        need(item['pools_unchanged'] and item['pools_before']==item['pools_after'] and
             all(p['num_threads']==1 for p in item['pools_before']),'pools')
        need(item['elapsed']<900 and item['peak_bytes']<4*2**30,'budget')
    need(all(digest(W/k)==v for k,v in run['outputs'].items()),'run pins')
    probes=tab('probes')
    checks=json.loads((W/'checks.json').read_bytes())
    need(len(checks)==38 and sum(r['result']=='expected rejection' for r in checks)==8,'checks')
    need(len(probes)==22 and probes[16]['case']=='equal_gap_two' and probes[17]['case']=='equal_gap_many','probes')
    need(abs(float(probes[16]['gap'])-float(probes[17]['gap']))<1e-14 and
         float(probes[16]['top_mass'])>.5>float(probes[17]['top_mass']),'counterexample')
    need(len(tab('moments'))==20 and all(float(r['delta_logz'])<=2e-9 and
           float(r['max_moment_abs_diff'])<=2e-11 for r in tab('moments')),'moments')
    need(len(tab('review_pairs'))==71 and all(float(r['abs_diff'])<=float(r['tolerance'])
          for r in tab('review_pairs')),'pairs')
    need(len(tab('failures'))==8,'failure register')
    key=lambda r:(r['scope'],r['design'],r['q_pct'])
    base={key(x):x for x in tab('crossings')}
    grid=tab('risk_curve')
    need(len(base)==24 and len(grid)==len(set((key(v),v['p']) for v in grid))==2928,'curve grid')
    for k,x in base.items():
        h=float(x['H4_H'])
        a=h+float(x['H4_ref'])-float(x['H4_D'])
        need(abs(float(x['p_star'])-h/a)<1e-12 and x['valid']=='10000',k)
    for row in grid:
        x=base[key(row)]
        h=float(x['H4_H'])
        value=h-float(row['p'])*(h+float(x['H4_ref'])-float(x['H4_D']))
        need(abs(value-float(row['delta_um']))<1e-12 and row['valid']=='10000' and
             float(row['lo95_um'])<=float(row['hi95_um']),'risk point')
    need((W/'curves.png').read_bytes()[:8]==b'\x89PNG\r\n\x1a\n','png')
    print('PASS 38 source entries, 20 moment cases, 22 probes, 71 comparisons, 38 checks, 2928 points')
if __name__=='__main__':
    need(sys.argv[1:] in ([],['--seal']),'arguments')
    expected=''.join(digest(W/n)+'  '+n+'\n' for n in sorted(NAMES)).encode()
    pin=W/'delivery.sha256'
    if len(sys.argv)==1:need(pin.read_bytes()==expected,'version mismatch')
    inspect()
    if sys.argv[1:]==['--seal']:
        with pin.open('xb') as f:f.write(expected)
    need(pin.read_bytes()==expected,'manifest')
    print('PASS S3-03 1.1',len(NAMES),'files',digest(pin))
