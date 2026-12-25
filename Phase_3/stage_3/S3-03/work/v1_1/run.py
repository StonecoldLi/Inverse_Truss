"""Build once with --build, otherwise verify independently without writes."""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
import platform,datetime,hashlib,subprocess,time,io,json,csv
from pathlib import Path
import numpy as np
import scipy,psutil,threadpoolctl
import curves,evaluate
from evaluate import check

W=Path(__file__).resolve().parent
D=W.parent
B=W.parents[2]
ROOT=W.parents[4]
R=D.parent/'review'
P=B/'S3-01'
Q=B/'S3-02'
LOG=[]
CODE=('run.py','moments.py','interface_check.py','evaluate.py','curves.py','plan.md')

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha(b):
    return hashlib.sha256(b).hexdigest()
def enc(obj):
    return (json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def records(blob):
    return list(csv.DictReader(io.StringIO(blob.decode('utf-8-sig'))))
def load(path,pin,role,fields):
    data=path.read_bytes()
    digest=sha(data)
    LOG.append(dict(at=now(),role=role,path=path.relative_to(ROOT).as_posix(),fields=fields,bytes=len(data),
               sha256=digest,decision='allow' if not pin or pin==digest else 'deny'))
    check(not pin or digest==pin,'source drift '+str(path))
    return data
def commit(name,blob,build):
    path=W/name
    if build:
        with path.open('xb') as f:f.write(blob)
    check(path.read_bytes()==blob,'output '+name)
    return sha(blob)
def pools():
    info=threadpoolctl.threadpool_info()
    check(info and all(i['num_threads']==1 for i in info),'not single threaded')
    return info

def metadata(v10):
    for path,pin in [
       (B/'astra_phase3_stage3_todo_v1.0_20261225.md','f43ae9750c87ad04768efa2dd325d7745958dbda930e8b64eb86a41b36b3b65a'),
       (P/'key/decision.md','a8be74b18c53acc3664ecde62155cc998f3ae6793b1871f86c8ca68c6464fea0'),
       (Q/'key/decision.md','80f97fdd6ad2f0beaccf39dfe01b1f6f54fbe95224c08136ad44a0e46bb32206'),
       (R/'review.md','5edebdd4c7f42d695710ba9e1c046029f2d034af04b15eb5288e9d667dee9306'),
       (R/'independent_audit.py','0be06e570057dc53acf103b41acb944198adfb3d0880aceda14faaa6cccb72fb')]:
        load(path,pin,'review','scope and implementation, read only')
    for n in ('policy.md','README.md','interface.md','interface_check.py','plan.md','uncertainty.py',
              'uncertainty.md','recalibration.csv','failures.csv','freeze_receipt.json','freeze_access.csv'):
        load(D/n,v10[n],'review','prior policy, design and run evidence')
    stream=records(load(P/'work/evaluation/streams.csv',
          '6284e7002297937921b22da660935e7839807b9556f3b7b67b9870970835ea9f','evaluation','task=S3-03'))
    exact=[r for r in stream if r['task']=='S3-03']
    check(len(exact)==1 and exact[0]['status']=='reserved_unused','stream roster')
    check([int(exact[0][k]) for k in ('cal_H','test_H','test_D','label_cal','mother_boot','recal_boot')]
          ==list(range(326120303,326120309)),'stream numbers')
    independent=json.loads(load(R/'independent_audit.json',
        '2af3151cbf4ce8834551595983c109dac8ed57470d2742253a22a609f6726418',
        'evaluation','part2_check2_and_leakage'))['part2_check2_and_leakage']
    old=independent['leakage_and_threshold_independence']['s303_registered_streams']
    check(len(old)==len([r for r in stream if '03' in str(r)])==7,'legacy broad selection')
    check([row for row in old if row['task']=='S3-03']==exact,'exact task')
    return independent

def replay(build):
    start=time.perf_counter()
    np.eye(2)@np.ones(2)
    pools()
    before=pools()
    for name in CODE:
        load(W/name,'9487172a72c15657ed678715cb490bd52d7359faed4126be90cb08b70407b1a3'
             if name=='plan.md' else None,'control','version')
    raw=load(D/'delivery.sha256','f840ab5e793c8df3ed2a29b94fd28f317eb557b686b7ddc1381b37b35f61d826','control','42 file manifest')
    v10=dict(line.split('  ',1)[::-1] for line in raw.decode().splitlines())
    check(len(v10)==42,'old manifest')
    pins=json.loads(load(D/'interface_checks.json',v10['interface_checks.json'],'control','sha256'))['sha256']
    for n,h in pins.items():
        load(Q/'work'/n,h,'control','pinned artificial interface code or manifest')
    obj=json.loads(subprocess.check_output([sys.executable,'-B','-X','utf8',str(W/'interface_check.py')],cwd=W,timeout=900))
    receipt=obj['receipt']
    check(receipt['pools_before']==receipt['pools_after'] and receipt['pools_unchanged'],'child pools')
    check(receipt['inputs']=={n:h for n,h in pins.items() if n.endswith('.py')},'child input pin')
    # The artificial packets are committed before any reference/evaluation comparison.
    data=obj['result']
    packet=enc(data)
    digest=commit('probe_packet.json',packet,build)
    frozen=now()
    print('PASS artificial packet',digest,flush=True)
    data=json.loads(load(W/'probe_packet.json',digest,'evaluation','frozen synthetic probes'))
    ref=metadata(v10)
    moments,pairs=evaluate.adjudicate(data,ref)
    for n,h in curves.PINS.items():
        check(h==v10[n],'summary version')
        load(D/n,h,'evaluation','fixed threshold aggregate / curves')
    derived=curves.build()
    derived.update({'moments.csv':curves.emit(moments),'probes.csv':curves.emit(data['cases']),
                    'review_pairs.csv':curves.emit(pairs),'checks.json':enc(data['checks'])})
    sources=[{k:v for k,v in r.items() if k!='at'} for r in LOG]
    derived['sources.csv']=curves.emit(sources)
    after=pools()
    mem=psutil.Process().memory_info()
    peak=getattr(mem,'peak_wset',mem.rss)
    elapsed=time.perf_counter()-start
    check(before==after and elapsed<900 and peak<4*2**30,'run budget')
    hashes={'probe_packet.json':digest}
    for k,v in derived.items():
        hashes[k]=commit(k,v,build)
    if build:
        hashes['access.csv']=commit('access.csv',curves.emit(LOG),True)
        commit('run.json',enc(dict(at=now(),packet_frozen_at=frozen,python=sys.version,numpy=np.__version__,
            scipy=scipy.__version__,cpu=platform.processor(),elapsed=elapsed,peak_bytes=peak,
            pools_before=before,pools_after=after,pools_unchanged=before==after,synthetic=receipt,
            outputs=hashes,role='historical summaries and deterministic interface tests only')),True)
    else:
        receipt=json.loads((W/'run.json').read_bytes())
        check(all(receipt['outputs'][k]==v for k,v in hashes.items()),'receipt pins')
        check(all(sha((W/k).read_bytes())==v for k,v in receipt['outputs'].items()),'prior output digest')
        for rec in (receipt,receipt['synthetic']):
            check(rec['pools_unchanged'] and rec['pools_before']==rec['pools_after'],'saved threads')
        events=records((W/'access.csv').read_bytes())
        late=[e for e in events if e['role'] in ('review','evaluation')]
        check(late and late[0]['path'].endswith('/probe_packet.json') and
              all(e['at']>=receipt['packet_frozen_at'] for e in late),'freeze order')
    print('PASS',len(moments),'moment cases,',len(data['cases']),'boundary cases,',len(pairs),
          'review comparisons,',len(data['checks']),'checks,',len(sources),'inputs,',
          round(elapsed,3),'seconds,',round(peak/2**20,1),'MiB')

if __name__=='__main__':
    check(sys.argv[1:] in ([],['--build']),'arguments')
    replay(bool(sys.argv[1:]))
