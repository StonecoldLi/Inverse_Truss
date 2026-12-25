"""Read-only by default. --full regenerates deterministic pilot and envelope in memory."""
import sys,io,hashlib,json,subprocess,csv,re
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parents[3]
S=D.parents[1]
CREATE=sys.argv[1:]==['--seal']
def need(q,msg):
    if not q: raise ValueError(msg)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return p.read_text(encoding='utf-8-sig')
def table(p):
    return list(csv.DictReader(io.StringIO(read(p))))
def manifest():
    acc={}
    def add(name,h,scope,fields):
        if name.startswith('Phase_3/stage_3/S3-02/work/'): return
        if name not in acc: acc[name]=dict(path=name,sha256=h,scope=scope,access='只读',fields=fields)
        else:
            need(h==acc[name]['sha256'],'multiple versions '+name)
            acc[name]['scope']+=' / '+scope
            acc[name]['fields']+=' / '+fields
    for r in table(D/'history/sources.csv'):
        add(r['path'],r['sha256'],'历史',r['locator'])
    for r in json.loads(read(D/'bounds/run.json'))['inputs']:
        add(r['path'],r['sha256'],'柱面界',r['fields'])
    for r in table(D/'evaluation/access.csv'):
        if r['role'] in ('issuer','version'):
            add(r['path'],r['sha256'],'接口',r['fields'])
    for file in ('v1_1/protocol.md','v1_2/README.md'):
        f=S/'S3-01/work'/file
        add(f.relative_to(R).as_posix(),sha(f),'01 补件','边界与限制')
    for name,row in acc.items():
        if sha(R/name)!=row['sha256']:
            need(not CREATE and name=='Phase_3/stage_3/astra_phase3_stage3_todo_v1.0_20261225.md',name)
            print('NOTE changed project registration, review latest decision before reuse.')
    rows=sorted(acc.values(),key=lambda x:x['path'])
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    p=D/'sources.csv'
    if CREATE and not p.exists():
        with p.open('xb') as f: f.write(buf.getvalue().encode('utf-8-sig'))
    need(table(p)==rows,'source roster')
    return set((R/r).resolve() for r in acc)

def main():
    inputs=manifest()
    files=[p for p in D.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='delivery.sha256']
    files=sorted(files,key=lambda p:p.as_posix())
    packet=''.join(sha(p)+'  '+p.relative_to(D).as_posix()+'\n' for p in files).encode()
    dst=D/'delivery.sha256'
    links=0
    for p in files:
        if p.suffix=='.md':
            for x in re.findall(r'\]\(([^)\n]*)\)',read(p)):
                t=(p.parent/x.split('#')[0]).resolve()
                need(t in inputs or t in files or t==dst, str(p)+' bad link '+x)
                links+=1
    need(len(table(D/'prior.csv'))==30 and len(table(D/'quadrature.csv'))==22 and len(table(D/'upper.csv'))==18,'tables')
    if not CREATE: need(packet==dst.read_bytes(),'manifest mismatch')
    jobs=['test_interface.py','quad_check.py','history/history.py','bounds/probes.py',
          'evaluation/freeze.py','evaluation/grade.py','evaluation/diagnostics.py']
    if '--full' in sys.argv:
        jobs=['evaluation/pilot.py','bound.py']+jobs
    for name in jobs:
        subprocess.run([sys.executable,'-X','utf8','-B',str(D/name)],check=True)
    if CREATE and not dst.exists():
        with dst.open('xb') as f: f.write(packet)
    need(packet==dst.read_bytes(),'manifest changed')
    print('PASS files',len(files),'sources',len(inputs),'links',links)
if __name__=='__main__': main()
