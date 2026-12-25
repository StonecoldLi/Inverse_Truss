"""Only the S3-01 1.2 synthetic L1 delta. Default mode writes nothing."""
import csv
import io
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

D = Path(__file__).resolve().parent
W, ROOT = D.parent, D.parents[4]
V = W/'v1_1'
S = W.parent.parent
K = W.parent/'key/decision.md'
T = S/'astra_phase3_stage3_todo_v1.0_20261225.md'
FILES = ['plan.md','README.md','sources.csv','fixture_submit.py','fixture_submission.json',
         'fixture.sha256','evaluation/fixture_score.py','evaluation/boundary.csv',
         'evaluation/fixture_scored.csv','evaluation/checks.json','verify.py']
CREATE = sys.argv[1:]==['--seal']

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def check_or_create(p, data):
    if CREATE and not p.exists():
        with p.open('xb') as f:
            f.write(data)
    if p.read_bytes()!=data:
        raise ValueError('difference '+str(p))

def main():
    names = io.StringIO(newline='')
    log = csv.writer(names,lineterminator='\n')
    log.writerow(['path','sha256','version','purpose','access','locator'])
    def record(p,version,role,locator,h=None):
        actual = digest(p)
        if h and actual!=h:
            raise ValueError('hash '+str(p))
        log.writerow([p.relative_to(ROOT).as_posix(),actual,version,role,'只读',locator])
    for folder,version,n,pin in [
        (W,'1.0',31,'308bc01ba377fcd2ea26a0010fc81c6880bf223b362cdeff9ac23ed87c27eeab'),
        (V,'1.1',24,'513c4dcee2b5c2ffcded0bc67858f69dd1a6721b870b9b0d71f061237ebff8bd')]:
        p = folder/'delivery.sha256'
        record(p,version,'旧包版本','L1-'+str(n),pin)
        rows = p.read_text(encoding='utf-8').splitlines()
        if len(rows)!=n:
            raise ValueError('manifest count')
        for i,row in enumerate(rows,1):
            h,f = row.split('  ')
            role,loc = {
                W/'fixture_submit.py':('原四杆夹具设计','L6-23'),
                W/'sources.csv':('登记前清单摘要','L2'),
                V/'sources.csv':('登记前清单摘要','L39'),
                V/'verify.py':('静读版本校验逻辑','L37,60-63'),
                V/'fixture_submit.py':('旧人工名单输入','L10-41'),
                V/'rules.py':('合成提交规则','L12-92'),
                V/'fixture_submission.json':('评价核预测','token'),
                V/'fixture.sha256':('评价核回执','L1'),
                V/'evaluation/fixture_score.py':('旧算法定位','L60-96'),
                V/'evaluation/fixture_scored.csv':('旧标签及对照，仅评价侧','L2-32')
            }.get(folder/f,('旧包完整性','delivery L'+str(i)))
            record(folder/f,version,role,loc,h)
    # The project checklist is a live register. Its state at handoff is provenance,
    # never an input to the L1 computation. Later registration must be visible.
    for p,v,loc,h in [
        (T,'原位登记 20261225','L59-92,106-142,569,581-585','356d87bc01814f8fc13ad419caca327268e2a98ec573171f1fdb2ee26f6d00f0'),
        (K,'K3-01 1.0','L5,17,106-126,155','a8be74b18c53acc3664ecde62155cc998f3ae6793b1871f86c8ca68c6464fea0')]:
        if digest(p)!=h:
            if CREATE:
                raise ValueError('registration changed before sealing')
            print('NOTE registration changed since handoff, recheck authority:',p.name)
        log.writerow([p.relative_to(ROOT).as_posix(),h,v,'交接依据，保留当时摘要','只读',loc])
    check_or_create(D/'sources.csv',names.getvalue().encode('utf-8-sig'))
    packet = ''.join(digest(D/f)+'  '+f+'\n' for f in FILES).encode()
    if not CREATE:
        check_or_create(D/'delivery.sha256',packet)
    for script in ('fixture_submit.py','evaluation/fixture_score.py'):
        subprocess.run([sys.executable,'-X','utf8','-B',str(D/script)],check=True)
    check_or_create(D/'delivery.sha256',packet)
    print('PASS old package hashes 31+24; S3-01 1.2 files',len(FILES))

if __name__=='__main__':
    main()
