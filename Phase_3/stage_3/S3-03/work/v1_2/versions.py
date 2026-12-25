"""Check registered versions without writing/restoring any file in the parent editions."""
import csv,hashlib,io,json,datetime
from pathlib import Path
W=Path(__file__).resolve().parent
D=W.parent
V=D/'v1_1'
B=D.parents[1]
ROOT=B.parents[1]
TODO=B/'astra_phase3_stage3_todo_v1.0_20261225.md'
KEY=D.parent/'key/decision.md'
OLD='f43ae9750c87ad04768efa2dd325d7745958dbda930e8b64eb86a41b36b3b65a'
NEW='163ee8b3d9111c8da691c28787615d724631655c182b701d984325e231118f9d'
NODE='1694a5e8c0767984724250bd9e5bd769d3c58a2e2fbbca1f87e0adb222eabd40'
PACK={D:('f840ab5e793c8df3ed2a29b94fd28f317eb557b686b7ddc1381b37b35f61d826',42),
      V:('3ae7c32f889b6e6713c9ed7f33aca4f648b0cd018507436ec3abddb6a9e11e62',24)}
LOG=[]

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def check(ok,msg):
    if not ok: raise ValueError(str(msg))
def sha(b):
    return hashlib.sha256(b).hexdigest()
def rel(f):
    return f.relative_to(ROOT).as_posix()
def read(path,expected,role):
    b=path.read_bytes()
    actual=sha(b)
    LOG.append(dict(at=now(),role=role,path=rel(path),bytes=len(b),sha256=actual,
                    result='match' if expected==actual else 'record' if expected is None else 'reject'))
    check(expected is None or expected==actual,'version mismatch '+rel(path))
    return b
def parse(blob):
    return csv.DictReader(io.TextIOWrapper(io.BytesIO(blob),encoding='utf-8-sig',newline=''))
def emit(rows):
    out=io.StringIO(newline='')
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('utf-8-sig')
def enc(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
def manifest(base,verify=True):
    pin,count=PACK[base]
    raw=read(base/'delivery.sha256',pin,'edition')
    rows=[line.split('  ',1) for line in raw.decode('ascii').splitlines()]
    names={n:h for h,n in rows}
    check(len(names)==len(rows)==count and all(Path(n).name==n for n in names),'manifest scope')
    if verify:
        for n,h in names.items():
            read(base/n,h,'hash_only')
    return names

def previous(current):
    # Only K3-03 decision lines 136-138. No permissive normalization or disk copy.
    check(sha(current)==NEW,'Unrecognized live checklist. Keep archived versions. Reconcile new registration separately.')
    rows=current.decode('utf-8').splitlines(keepends=True)
    check(len(rows)==599 and all(x.endswith('\r\n') for x in rows),'line endings')
    check(rows[592].startswith('**2026-12-26 · K3-03') and rows[598].startswith('**结束条件'),'section')
    del rows[592:598]
    for i in (239,240,242):
        check(rows[i-1].startswith('- [x]'),'checkmark')
        rows[i-1]=rows[i-1].replace('- [x]','- [ ]',1)
    check(rows[243].count('前期思考/')==3,'source prefix')
    rows[243]=rows[243].replace('前期思考/','')
    rows[245]='**本项记录**　待执行。登记时填写日期、执行版、独审路径、节点路径和仍未测事项。\r\n'
    rows[570]='| S3-03 | 待登记 | 待审 | K3-03 待定 | — |\r\n'
    prior=''.join(rows).encode('utf8')
    check(len(prior)==69886 and sha(prior)==OLD,'pre-registration content mismatch')
    return prior

def audit():
    data=read(KEY,NODE,'node')
    check(OLD.encode() in data and NEW.encode() in data,'decision pins')
    pins={base:manifest(base) for base in (D,V)}
    current=read(TODO,NEW,'live_checklist')
    old=previous(current)
    # Negative control: a change outside the known nodes must never become acceptable.
    try: previous(current+b' ')
    except ValueError: pass
    else: raise ValueError('unknown revision accepted')
    logs=[]
    for base,n in [(D,106),(V,38)]:
        sources=list(parse(read(base/'sources.csv',pins[base]['sources.csv'],'source_index')))
        check(len(sources)==n and sum(r['path']==rel(TODO) for r in sources)==1,'source rows')
        for i,r in enumerate(sources,2):
            is_todo=r['path']==rel(TODO)
            if base==D and not is_todo: continue   # do not re-open Stage 2 input archives
            path=ROOT/r['path']
            check(path.resolve().is_relative_to(B.resolve()),'source domain')
            if is_todo:
                check(i==(102 if base==D else 18),'old checklist key')
                blob=old
            else:
                blob=read(path,r['sha256'],'1.1_source')
            check(sha(blob)==r['sha256'] and len(blob)==int(r['bytes']),r['path'])
            logs.append(dict(edition='1.0' if base==D else '1.1',source_line=i,path=r['path'],
                method='K3-03_in_memory' if is_todo else 'file',bytes=len(blob),sha256=sha(blob)))
    return pins,logs

if __name__=='__main__':
    _,rows=audit()
    print('PASS both original manifests (42 + 24), old checklist (69886 bytes), 38 v1.1 inputs, unknown-version rejection')
