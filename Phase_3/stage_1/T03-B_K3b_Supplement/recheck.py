"""Offline K3b checks. No import of training, inference, or historical audit scripts."""
import os, sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv, hashlib, json, datetime, traceback, time
from collections import Counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

D=Path(__file__).resolve().parent
S=D.parent
A,B,V,K=[S/p for p in ('T03-A','T03-B','T03-B_Revision','T03-B_Review_KR')]
todo=S.parent/'astra_phase3_stage1_todo_v1.0_20261221.md'
dest=D/'tables'
logdir=D/'runs'
checks={}
event=Counter()
def guard(name,args):
    if name!='open' or not isinstance(args[0],(str,bytes)): return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    w=bool(args[2] & (os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND))
    if w and not (dest in p.parents or logdir in p.parents):raise PermissionError(p)
    if S.parent.parent not in p.parents:return
    r=p.relative_to(S.parent.parent).as_posix()
    if not (p==todo or any(q in p.parents for q in [B,V,D,K,A,S/'T03-B_Review'])):raise PermissionError(p)
    if A in p.parents and p.relative_to(A).parts[0] not in ('manifest.csv','split.csv','private','replay','registry',
            'clean_delta','fit_delta','targets','checks','advanced.py','delta_pins.json','exclude.csv'):raise PermissionError(p)
    event[r,'write' if w else 'read']+=1

def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
        return h.hexdigest()
def obj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def read(p,**kw):
    return pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip',low_memory=False,
        dtype={k:str for k in ['g','top','member','member2','first','pair_first','pair_rates','role','screen','pair_set']},**kw)
def save(k,t):
    p=dest/(k+'.csv')
    data=pd.DataFrame(t).to_csv(index=False,float_format='%.15g',line_terminator='\n').encode('utf-8-sig')
    if p.exists():
        assert p.read_bytes()==data,('Existing file differs',k)
    else:
        with p.open('xb') as f:f.write(data)
def note(k,v):
    checks[k]=v
    print(k,v,flush=True)
def equal(a,b,k,atol=1e-11):
    if not np.allclose(a,b,rtol=0,atol=atol,equal_nan=True):
        mask=~np.isclose(a,b,rtol=0,atol=atol,equal_nan=True)
        i=np.flatnonzero(mask)[0]
        raise ValueError((k,i,np.asarray(a).flat[i],np.asarray(b).flat[i]))
def pins():
    cfg=obj(V/'config.json')['source_hashes']
    for d,n,v in [(B,892,'09bbb38aea5e10d9a8fb4ba789227c5be57aeb1178a95dea92979128131f0b5f'),
                  (V,507,'c5403791a92edd29f578c5d879e53d5056fdfcde9f3186baf16dd10841b5179b')]:
        assert sha(d/'manifest.csv')==v
        m=rows(d/'manifest.csv')
        assert len(m)==len(set(r['file'] for r in m))==n
        for r in m:
            p=(d/r['file']).resolve()
            assert d in p.parents and p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256'],p
        note(d.name+'_verified',n)
    assert sha(A/'manifest.csv')==cfg['a'] and sha(B/'manifest.csv')==cfg['b']
    assert sha(K/'checklist_v1.9.txt')==cfg['list']==obj(V/'inventory.json')['checklist_sha']
    snapshot=sha(D/'checklist_v1.10.txt')
    assert snapshot=='3ad030ae0def01feb8b15b2b676d1240b80535b5a8744125167e06338fc3de57'
    note('live_matches_KR_snapshot',todo.is_file() and sha(todo)==snapshot)
    assert sha(K/'paired_review.csv')=='7677f06b2ca9efbd2a4465dc17edd11ede35af78e56a47419f53a5db5b4ec479'
    assert all(sha(d/'split.csv')==sha(A/'split.csv') for d in [B,V])
    aidx={r['file']:r['sha256'] for r in rows(A/'manifest.csv')}
    for k in ['split.csv','private/cases.csv']+[f'{t}/{g}.npz' for g in range(25,55) for t in ('registry','replay')]:
        assert aidx[k]==sha(A/k),k
    note('checklist_v1.9_v1.10',[cfg['list'],snapshot])
    h=rows(V/'inputs.csv')
    assert len(h)==264 and len({r['file'] for r in h})==264
    for row in h:
        if row['check']=='previously_opened_by_third_only':continue
        p=(S.parent.parent/row['file']).resolve()
        assert row['check']=='hashed' and any(q in p.parents for q in [A,B,S/'T03-B_Review'])
        assert sha(p)==row['sha256'],row
    assert sum(row['check']=='hashed' for row in h)==209
    note('input_hashes_and_unopened_third_sources',[209,55])
    files=obj(V/'evaluation/submitted.json')['files']
    for p,v in files.items():assert sha(V/p)==v,p
    lock=obj(V/'evaluation/receipt.json')
    assert lock['submitted']==sha(V/'evaluation/submitted.json')
    a,b=(obj(V/'transfer'/p) for p in ['opening.json','restart.json'])
    assert a['pin']==dict(b['pin'],**{'transfer.py':sha(V/'history/transfer_first.txt')})
    for p,v in b['pin'].items():assert sha(V/p)==v,p
    proc=read(V/'process.csv')
    assert proc.query("command=='score'").ended.item()<a['time']<b['time']
    assert proc.query("command=='third'").ok.tolist()==[0,1]
    note('submitted_bindings',len(files))
def history():
    hist=[]
    for r in rows(B/'manifest.csv'):
        p=B/r['file']
        if p.suffix!='.json':continue
        j=obj(p)
        if not isinstance(j,dict) or not ('blocked' in j or r['file']=='response_check.json'):continue
        k=p.with_suffix('.csv')
        for x,y in [('technical.csv','technical_access.csv'),('job_','events_'),('process_','access_')]:
            k=k.with_name(k.name.replace(x,y))
        if p.name=='response_check.json':
            events=j['events'];block=sum(1-x[-1] for x in events);kind='embedded'
        else:
            events=rows(k);block=sum(1-int(x['allowed']) for x in events);kind='csv'
            assert block==j['blocked'],r
            if 'events' in j and len(events)!=j['events']:
                tail=events[j['events']:]
                assert r['file'].startswith('eval/logs/') and [x['event'] for x in tail]==['os.mkdir','open','open']
                assert all((x.get('file') or x.get('path')).endswith(k.name) for x in tail[1:])
        hist.append(dict(file=r['file'],ok=int(j.get('ok',True)),count=len(events),blocked=block,source=kind,
                         declared=j.get('events') if kind=='csv' else len(events)))
    h=pd.DataFrame(hist)
    assert len(h)==76 and h.ok.sum()==69 and h.query('ok==1').blocked.sum()==0
    n=len(rows(B/'physical/logs/summary_02/diagnostics.csv'))
    assert n==334 and h.query("source=='csv'")['count'].sum()+n==29090
    save('original_logs',h)
    note('original_logs_csv_events_embedded_diagnostics',[len(h),int(h['count'].sum())-10,10,n])
    process={r['receipt']:r for r in rows(V/'process.csv')}
    preserved=obj(V/'inventory.json')['preserved_receipts']
    more=[]
    seals=[]
    for k in sorted(set(process)|set(p.relative_to(V).as_posix() for p in (V/'receipts').glob('*.json'))):
        p=V/k;j=obj(p);ev=rows(p.with_suffix('.csv'))
        assert j['events_sha256']==sha(p.with_suffix('.csv')) and len(ev)==j['events']
        assert j['blocked']==0 and all(int(x['allowed']) for x in ev)
        if k in process:
            r=process[k]
            assert (sha(p),len(ev),int(j['ok']))==(r['sha256'],int(r['events']),int(r['ok']))
        if k in preserved:assert sha(p)==preserved[k]
        if 'manifest' in j.get('result',{}) and j['job'] in ('index','verify'):
            assert j['ok'] and j['result']['manifest']==sha(V/'manifest.csv')
            seals.append((j['job'],k))
        more.append(dict(file=k,group='process' if k in process else 'receipt',job=j['job'],ok=int(j['ok']),
                         count=len(ev),blocked=j['blocked'],sha=sha(p),event_sha=j['events_sha256']))
    t=pd.DataFrame(more)
    assert len(process)==34 and set(preserved)<=set(t.file)
    assert {'index','verify'}<={job for job,k in seals}
    note('manifest_receipts',seals)
    assert t.query("group=='process'")['count'].sum()==15724
    save('revision_logs',t)
    for g,q in t.groupby('group'):note(g+'_records_ok_events',[len(q),int(q.ok.sum()),int(q['count'].sum())])

def main():
    pins()
    history()
    sp=read(V/'split.csv').set_index('g')
    truth=read(A/'private/cases.csv')
    assert sp.parent.nunique()==55 and len(truth)==6211 and not truth.duplicated(['g','row']).any()
    assert (truth.parent==truth.g.map(sp.parent)).all() and (truth.fold==truth.g.map(sp.fold)).all()
    v=truth.query("noise!='clean'")
    for key in ['baseline_id','innovation_id','group']:
        assert v.groupby(key)[['fold','pool','g']].nunique().max().max()==1,key
    a,b,c=[set(zip(z.g,z.member)) for z in [truth.query('pool==@q and kind=="single"') for q in ('fit','held','dev')]]
    assert not (a&b or a&c or b&c) and [len(a),len(b),len(c)]==[600,150,180]
    note('split',[len(a),len(b),len(c)])
    cuts,x=check_cases(sp,truth)
    paired(x)
    diagnosis(x,sp,truth)
    census(sp,truth,cuts)
    risk_check(sp)
    for p in (B,V):assert sha(p/'manifest.csv')==checks[p.name+'_manifest_before']
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    started=time.perf_counter()
    dest.mkdir(exist_ok=True);logdir.mkdir(exist_ok=True)
    sys.addaudithook(guard)
    run=datetime.datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
    info={'run':run,'command':[sys.executable,'-I','-B','recheck.py'],'checks':checks,'ok':False,
          'version':[sys.version,np.__version__,pd.__version__],'threads':threadpool_info()}
    try:
        for p in [B,V]:checks[p.name+'_manifest_before']=sha(p/'manifest.csv')
        for p in ['cases.py','analysis_tables.py','all_bars.py','tail_rank.py']:
            exec(compile((D/p).read_bytes(),p,'exec'),globals())
        main()
        info['tables']={p.name:sha(p) for p in sorted(dest.glob('*.csv'))}
        info['scripts']={p.name:sha(p) for p in sorted(D.glob('*.py'))}
        info['ok']=True
    except BaseException:
        info['error']=traceback.format_exc()
        raise
    finally:
        p=logdir/(run+'.csv')
        counts=sorted(event.items())
        with p.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['project_path','mode','opens'])
            w.writerows((r,m,n) for (r,m),n in counts)
        info.update(access_sha=sha(p),seconds=time.perf_counter()-started)
        p.with_suffix('.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
        print('receipt',run,'ok',info['ok'])
