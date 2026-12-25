"""S3-02 1.1. Verify two immutable, separately scoped manifests. Read only by default."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

V=Path(__file__).resolve().parent
W=V.parent
R=W.parents[3]
E=V/'evaluation'
REVIEW=W.parent/'review'
PINS={
    W/'delivery.sha256':'01a4798e2f1bb7a8b9a0eb690c22371787c051220133414716eb4522e2a64835',
    REVIEW/'review.md':'aab3c20934a7833e5bd28f7a8ebd8dbdc171f8f5793431ed5f697d03f2fe9023',
    REVIEW/'independent_audit.py':'0dd7972cb94f70fd865e82fa90eca6c91405c75a085782129fce018afc633072',
    REVIEW/'independent_audit.json':'dbe51c435e8a057368f49e6902d7134588dbcb5b1ecb20a7fee67e01d8356a1e',
}
SEAL=V/'delivery.sha256'


def need(ok,msg):
    if not ok:
        raise ValueError(str(msg))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def obj(p):
    return json.loads(p.read_bytes())


def baseline():
    for p,h in PINS.items():
        need(digest(p)==h,p)
    paths=set(PINS)
    files=(W/'delivery.sha256').read_text(encoding='utf8').splitlines()
    need(len(files)==63,'baseline roster')
    for row in files:
        h,name=row.split('  ',1)
        p=W/name
        need(p not in paths and p.resolve().is_relative_to(W) and digest(p)==h,name)
        paths.add(p)
    src=table(W/'sources.csv')
    need(len(src)==84,'source roster')
    for x in src:
        p=R/x['path']
        h=digest(p)
        if h!=x['sha256'] and p.name=='astra_phase3_stage3_todo_v1.0_20261225.md':
            print('NOTE live checklist changed, recheck latest registration before reuse',h)
        else:
            need(h==x['sha256'],p)
        paths.add(p)
    return paths


def delta(paths):
    files=sorted([p for p in V.rglob('*') if p.is_file() and p!=SEAL
                  and '__pycache__' not in p.parts],key=lambda p:p.as_posix())
    paths.update(files)
    for p in files:
        if p.suffix=='.md':
            for ref in re.findall(r'\]\(([^)\n]*)\)',p.read_text(encoding='utf-8-sig')):
                q=(p.parent/ref.split('#')[0]).resolve()
                need(q==SEAL or q in paths,(p,ref))
    return ''.join(digest(p)+'  '+p.relative_to(V).as_posix()+'\n' for p in files).encode()


def trace(paths):
    match=obj(E/'match.json')
    rec=obj(E/'receipt.json')
    need(match['receipt']==digest(E/'receipt.json') and match['truth_sha256']==digest(W/'evaluation/truth.csv'),'chain')
    need(rec['issues']==0 and rec['rows']==1109600 and rec['n']==620,'pilot size')
    need(match['checked_vectors']==1860 and match['prediction_bytes_equal'] is True,'replay')
    need(len(rec['prediction_sha256'])==3 and len(rec['resources'])==3,'receipt coverage')
    for folder,key in ((W/'evaluation','prediction_sha256'),(E,'resources')):
        for name,h in rec[key].items():
            need(folder/name in paths and digest(folder/name)==h,name)
    need(rec['at']<=min(x['at'] for x in match['access'])<=match['at'],'freeze order')
    events=table(E/'access.csv')
    fields={'stdin/model':'T,rho,role','stdin/case':'delta','stdin/stop':''}
    sent=collections.Counter()
    for row in events+match['access']:
        need(row['decision']=='allow','unexpected access')
        if row['role']=='send':
            need(fields.get(row['path'])==row['fields'],'unexpected input')
            sent[row['path']]+=1
        elif row['role']=='receive':
            need(row['path'] in ('stdout/model','stdout/case','stdout/stop'),'reply')
        else:
            p=R/row['path']
            need(p in paths and digest(p)==row['sha256'],p)
    need(sent=={'stdin/model':70,'stdin/case':620,'stdin/stop':1},'transport count')
    print('PASS receipt, versions and input whitelist',len(events),'+',len(match['access']))


def check_review():
    a=obj(REVIEW/'independent_audit.json')
    up=a['part3_cylindrical_bounds']['upper_18_rows']
    old=table(W/'upper.csv')
    need(len(old)==len(up)==18,'upper coverage')
    for r,u in zip(old,up):
        need((r['layout'],int(r['grid']),r['price_rule'])==(u['layout'],u['grid'],u['price_rule']),'bound key')
        need(float(r['upper_outward'])==u['work_upper_outward']>=max(u['ind_exact_pad'],u['ind_exact_unpad'])
             and u['bracket_violations']==u['term_under_violations']==0,'reviewed sum')
    for r in table(V/'tail.csv'):
        u=up[int(r['upper_line'])-2]
        need([int(r[k]) for k in ('weak','strong')]==[u['gt25_weak'],u['gt25_strong']],'tail groups')
    # This check only evaluates the fully successful pilot. Never silently extrapolate failure counts.
    cases=table(W/'evaluation/scored.csv')
    need(not table(W/'evaluation/failures.csv') and len(cases)==1650 and all(x['status']=='ok' for x in cases),'hold failed pilot')
    need(all(int(x['over_budget'])==int(x['failed'])==0 and x['formal']=='not_run_K3-01_M2_M3'
             for x in table(W/'prior.csv')),'scope')
    index={(x['scope'],x['token'],x['method']):x for x in cases}
    need(len(index)==1650,'duplicate cases')
    cb=[(x,index[scope,key,'C']) for (scope,key,m),x in index.items() if m=='B']
    need(all(x[f]==y[f] for x,y in cb for f in ('alarm','R3','R1','write')),'pilot flip')
    need(sum(x['issued']!=y['issued'] for x,y in cb)==4,'order differences')
    x=cases[711]
    need(x['token']=='4a70680e620af0632f7c749b' and x['kind']=='disc' and
         x['truth']=='1340' and x['write']=='587' and x['alarm']=='1','G31')
    h=table(W/'history/historical.csv')
    for i,n,graph,sample in [(5,973,4.8618,4.8492),(13,1033,5.1704,5.1483)]:
        x=h[i-2]
        need(int(x['B_fp'])==n and int(x['h'])==20065 and round(100*n/20065,4)==sample
             and round(100*float(x['B_graph_FP']),4)==graph,'historical weights')
    print('PASS 18 audit rows, 3 tail splits, original pilot status and event denominators')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--cross-env',action='store_true',help='numerical comparison for quadrature only')
    mode.add_argument('--full',action='store_true',help='also regenerate pilot and 18 original sums')
    mode.add_argument('--seal',action='store_true',help='once only, create distinct delta manifest')
    a=parser.parse_args()
    paths=baseline()
    packet=delta(paths)
    if a.seal:
        need(not SEAL.exists(),'already sealed')
    else:
        need(packet==SEAL.read_bytes(),'1.1 manifest difference')
    trace(paths)
    check_review()
    def run(p,*args):
        subprocess.run([sys.executable,'-B','-X','utf8',str(p),*args],check=True)
    run(V/'quad_check.py',*(['--cross-env'] if a.cross_env else []))
    run(V/'test_delta.py')
    run(V/'timing.py')
    run(V/'tail_check.py')
    if not a.cross_env:
        for name in ('history/history.py','bounds/probes.py','evaluation/freeze.py',
                     'evaluation/grade.py','evaluation/diagnostics.py'):
            run(W/name)
    if a.full:
        run(E/'pilot.py')
        run(W/'bound.py')
    need(packet==delta(paths),'packet changed')
    if a.seal:
        with SEAL.open('xb') as f:
            f.write(packet)
    print('PASS 63 originals, 84 sources, 3 review inputs,',len(packet.splitlines()),'revision files')


if __name__=='__main__':
    main()
