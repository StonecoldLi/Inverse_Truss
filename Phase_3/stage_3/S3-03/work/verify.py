"""Default read-only verification. --full runs all computations without --build."""
import csv,sys,re,json,subprocess,hashlib
from pathlib import Path
W=Path(__file__).resolve().parent
ROOT=W.parents[3]
FILES="""README.md access.csv actions.csv archive.py audit_csv.py bootstrap_access.csv bootstrap_run.json
by_scope.csv check_cases.py decisions.npz examples.csv failures.csv freeze.py freeze_access.csv
freeze_receipt.json h4.py h4_access.csv h4_check.csv h4_run.json history.py history_access.csv
history_run.json interface.md interface_check.py interface_checks.json inventory.py metrics.py
plan.md policy.md recal_plan.md recalibration.csv reconciliation.csv risk_by_graph.csv run_boot.py
sources.csv tails.csv thresholds.csv tradeoff.csv uncertainty.csv uncertainty.md uncertainty.py verify.py""".split()

def check(t,why):
    if not t: raise ValueError(why)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def table(n):
    with (W/n).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            check(None not in row and None not in row.values(),n)
            yield row
def inspect():
    check(len(FILES)==len(set(FILES)),'duplicate name')
    paths={W/s for s in FILES+['delivery.sha256']}
    for r in table('sources.csv'):
        paths.add(ROOT/r['path'])
    for doc in [s for s in FILES if s.endswith('.md')]:
        for name in re.findall(r'\]\(([^)]+)\)',(W/doc).read_text(encoding='utf8')):
            p=(W/name.split('#')[0]).resolve()
            check(p in paths and (p.name=='delivery.sha256' or p.is_file()),(doc,name))
    for name,n in dict(actions=240000,tradeoff=32,risk_by_graph=480,tails=208,by_scope=80,
               thresholds=16,examples=10,uncertainty=58,recalibration=54,reconciliation=86,
               h4_check=60,sources=106,access=192,failures=11).items():
        check(sum(1 for _ in table(name+'.csv'))==n,name+' rows')
    for f in ('uncertainty','recalibration'):
        check(all(x['reps']==x['valid'] and x['status']=='historical_only' for x in table(f+'.csv')),f)
    for name in ('history','bootstrap','h4'):
        report=json.loads((W/(name+'_run.json')).read_bytes())
        check(all(digest(W/n)==h for n,h in report['sha256'].items()),name+' run')
    for r in table('reconciliation.csv'):
        check(r['status']=='PASS' and (r['precision']!='display' or float(r['max_abs_diff'])==0.),r)
    print('PASS delivery rows, local links and runtime pins',flush=True)
def run(name):
    subprocess.run([sys.executable,'-B','-X','utf8',str(W/name)],cwd=ROOT,check=True,timeout=900)
if __name__=='__main__':
    arg=sys.argv[1:]
    check(arg in ([],['--full'],['--seal']),'arguments')
    manifest=W/'delivery.sha256'
    raw=''.join(digest(W/n)+'  '+n+'\n' for n in sorted(FILES)).encode()
    if arg!=['--seal']: check(raw==manifest.read_bytes(),'delivery digest')
    inspect()
    if arg:
        for code in ('freeze.py','inventory.py','interface_check.py','history.py','check_cases.py',
                     'h4.py','run_boot.py','audit_csv.py'):
            run(code)
        check(raw==''.join(digest(W/n)+'  '+n+'\n' for n in sorted(FILES)).encode(),'delivery changed')
    if arg==['--seal']:
        with manifest.open('xb') as f: f.write(raw)
    check(raw==manifest.read_bytes(),'manifest')
    print('PASS',len(FILES),'files',digest(manifest))
