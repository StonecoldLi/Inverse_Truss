"""S3-01 v1.1. No history programs or review programs are executed here."""
import csv, io, json, re, subprocess, sys
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path

D = Path(__file__).resolve().parent
W, ROOT = D.parent, D.parents[4]
R = W.parent/'review'
SEAL = sys.argv[1:]==['--seal']
BASE = '308bc01ba377fcd2ea26a0010fc81c6880bf223b362cdeff9ac23ed87c27eeab'
FILES = """README.md plan.md source_plan.md claims.csv outline_delta.md protocol.md issues.md
sources.csv arithmetic.py arithmetic.json coupling.py coupling.json crosscheck.py crosscheck.json
lineage.py lineage.json rules.py fixture_submit.py fixture_submission.json fixture.sha256
evaluation/fixture_score.py evaluation/fixture_scored.csv evaluation/checks.json verify.py""".split()
def need(ok, reason):
    if not ok:
        raise ValueError(reason)
def read(p):
    return p.read_text(encoding='utf-8-sig')
def table(p):
    return list(csv.DictReader(io.StringIO(read(p))))
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def create_or_check(p,raw):
    if SEAL and not p.exists():
        with p.open('xb') as f:
            f.write(raw)
    need(p.read_bytes()==raw, 'different '+p.name)
def sources():
    docs = {}
    def add(key,p,version,locator,role='开放证据复核',pin=None):
        raw = p.read_bytes()
        h = sha256(raw).hexdigest()
        if pin:
            need(h==pin,key+' hash')
        rel = p.relative_to(ROOT).as_posix()
        need(key not in docs and rel not in {r['path'] for r in docs.values()}, key+' duplicate')
        docs[key] = dict(alias=key,path=rel,version=version,role=role,access='只读',locator=locator,
                         sha256=h,bytes=len(raw),lines=len(raw.decode('utf-8-sig').splitlines()))
    add('BASE',W/'delivery.sha256','S3-01 1.0','31件','摘要核验',BASE)
    names = {'protocol.md':'PR','outline_delta.md':'O','fixture_submit.py':'FS','evaluation/fixture_score.py':'FE',
             'split.csv':'SP','45endpoints.csv':'EP','evidence.py':'EG','references.csv':'REF','claims.csv':'CL',
             'fixture_submission.json':'OLD','evaluation/fixture_scored.csv':'SCO','evaluation/streams.csv':'SEEDS'}
    for i,line in enumerate(read(W/'delivery.sha256').splitlines(),1):
        h,name = line.split('  ')
        role = {'OLD':'人工提交侧仅取旧虚构权重与状态，核原输出','SCO':'评价侧回归','SEEDS':'评价侧只核登记状态'}.get(names.get(name),'摘要核验及原版对照')
        add(names.get(name,'W%02d'%i),W/name,'S3-01 1.0','delivery L%d'%i,role,h)
    need(len(docs)==32,'v1.0')
    for k,name,where in [('REV','review.md','L9-175'),('IA','independent_audit.json','s204/s205/s206'),
                         ('SC','supplementary_checks.json','L28-133'),('IR','independent_audit.py','只查实现'),
                         ('SR','supplementary_checks.py','存档身份')]:
        add(k,R/name,'S3-01 独审 20261225',where,'审阅附件，不执行')
    registered = {}
    for src in ('sources.csv','sources45.csv','sources6.csv','sources_known.csv'):
        for row in table(W/src):
            registered[row['path']]=row['sha256']
    def inherited(k,p,version,loc):
        add(k,ROOT/p,version,loc,pin=registered[p])
    for row in table(W/'sources.csv'):
        k = row['alias']
        if k in ('T','U','V','B','P','J','Y','Q','G','T1','G4r','M','N'):
            version = ('ver_2' if k in ('V','B','P','J','Y','Q') else
                       '20261225' if k in ('U','T') else 'Stage 1' if k in ('G','T1') else 'Stage 2')
            inherited(k,row['path'],version,'原索引 '+k+'，详见 claims')
    for k,p,loc in [('E1','S2-04/work/recovery.csv','1.0.1 g/j/group/method'),
                    ('E2','S2-04/work_v1_0_2/recovery.csv','1.0.2 g/j/group/method'),
                    ('EC','S2-04/work_v1_0_2/endpoint_changes.csv','1.0.2 L2'),
                    ('RF','S2-06/work/refine/overall.csv','L4,8'),('TR','S2-06/work/transfer/overall.csv','L2,9,10,17'),
                    ('CT','S2-06/work/continuous/overall.csv','L3,6,7,9,12,13')]:
        inherited(k,'Phase_3/stage_2/'+p,'Stage 2 开放历史',loc)
    for k,rel in [('E2R','work_v1_0_2/README.md'),('E2P','work_v1_0_2/reproduction.md'),
                  ('E3R','work_v1_0_3/README.md'),('E3P','work_v1_0_3/reproduction.md')]:
        inherited(k,'Phase_3/stage_2/S2-04/'+rel,'S2-04','代理出处检索')
    for k,rel,loc in [('AR','review.md','L29,66-73,102-105,195'),('AD','audit_summary.json','check_B'),
                      ('AF','independent_audit.py','L142-145,230-236,245-246,486-489,555-556,584-644,734-741,968-980'),
                      ('CO','multi_rod_coupling_audit.csv','L2-21')]:
        add(k,ROOT/'Phase_3/stage_2/S2-04/review'/rel,'S2-04 开放审阅',loc,'历史评价诊断，代码只读')
    for k,path,loc in [('PX','Phase_3/stage_1/T03-B/proxy/README.md','L33,46'),
                       ('FR','Phase_3/stage_1/T03-B/proxy/frozen.py','L16-46,115-133,166-187'),
                       ('OP','Phase_2/stage_2/03/ops.py','L54-60,89-125,141-158'),
                       ('MD','Phase_2/stage_3/03/model03.py','L60-62,99-119,127-157')]:
        add(k,ROOT/path,'U L645、AR L29 引用版本',loc,'静态源码及说明，不加载模型')
    s = io.StringIO(newline='')
    wr = csv.DictWriter(s,fieldnames=list(docs['BASE']),lineterminator='\n')
    wr.writeheader()
    wr.writerows(docs.values())
    create_or_check(D/'sources.csv',s.getvalue().encode('utf-8-sig'))
    return docs

def audit(docs):
    rows = table(D/'claims.csv')
    ids = {r['ID'] for r in rows}
    need(len(ids)==len(rows)==17 and {'M1','M2','M3-A','M3-J','M3-W','M4','M5-G','M5-R','M5-J','M5-D','M5-P','M5-I','M5-N'}<=ids,'coverage')
    old = {r['ID'] for r in table(W/'claims.csv')}
    need(len(old)==30 and len(table(W/'references.csv'))==46,'base registers')
    seeds = table(W/'evaluation/streams.csv')
    vals = [v for r in seeds for v in list(r.values())[1:10]]
    need(len(vals)==len(set(vals))==63 and all(r['status']=='reserved_unused' for r in seeds),'stream register')
    def lines(loc,total):
        for part in loc.split(','):
            seg = list(map(int,part.split('-')))
            need(1<=seg[0]<=seg[-1]<=total,loc)
    for r in rows:
        need(None not in r and all(r.values()),r['ID'])
        ref = r['关联原条目或条款']
        need(ref in old or ref.startswith('协议 L'),ref)
        lines(r['独审行'],docs['REV']['lines'])
        for item in r['原件与行键'].split():
            k,x = item.split(':',1)
            need(k in docs,k)
            if x[0].isdigit():
                lines(x,docs[k]['lines'])
        for item in r['1.1复核定位'].split():
            name,x = item.split(':',1)
            need(name in FILES or name=='../references.csv',name)
            if x[0].isdigit():
                lines(x,len(read(D/name).splitlines()))
    cp = json.loads(read(D/'arithmetic.json'))['cp']
    report = read(D/'outline_delta.md')
    need(cp['changed']==1 and len(cp['endpoints'])==24 and '79.229%' not in report,'report')
    corrected = read(W/'outline_delta.md').splitlines()[48].replace('79.229%','79.228%')
    need(report.splitlines().count(corrected)==1,'replacement')
    for r in json.loads(read(D/'arithmetic.json'))['noise']['statistics']:
        need(format(r['std_microstrain'],'.4f') in report,r['metric'])
    l = json.loads(read(D/'lineage.json'))
    need(Counter(x['status'] for x in l['synthetic'].values())=={'reject':9,'hold':11,'clear':5},'lineage')
    need(l['development']['split']['groups']==30,'register')
    allowed = {ROOT/r['path'] for r in docs.values()}|{D/name for name in FILES+['delivery.sha256']}
    links = 0
    for name in FILES:
        if name.endswith('.md'):
            for link in re.findall(r'\]\(([^)]+)\)',read(D/name)):
                p = (D/link.split('#')[0]).resolve()
                need(p in allowed, f'{name} {link}')
                links+=1
    print('PASS',len(docs),'source hashes, 31 originals, 17 decisions,',links,'document links')

if __name__=='__main__':
    docs = sources()
    for file in ('fixture_submit.py','evaluation/fixture_score.py','lineage.py','arithmetic.py','coupling.py','crosscheck.py'):
        subprocess.run([sys.executable,'-X','utf8','-B',str(D/file)],check=True)
    audit(docs)
    data = ''.join(digest(D/p)+'  '+p+'\n' for p in FILES)
    create_or_check(D/'delivery.sha256',data.encode())
    print('PASS S3-01 v1.1',len(FILES),'files',datetime.now().astimezone().isoformat(timespec='seconds'))
