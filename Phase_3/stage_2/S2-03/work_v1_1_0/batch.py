"""Run graph shards with bounded parallelism. No data-dependent job selection."""
import sys,json,os,subprocess,time,datetime,hashlib
from pathlib import Path
import psutil
W=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ticket(tag,g):return W/f'artifacts/{tag}/g{g}/receipt.json'
def has(tag,g):return ticket(tag,g).exists()
G=[53,44,34,54,43,33,52,42,32,51,41,31,50,40,30,49,39,29,48,38,28,47,37,27,46,36,26,45,35,25]
assert sorted(G)==list(range(25,55))
stamp=lambda:datetime.datetime.now().astimezone().isoformat()
for tag in sys.argv[1:]:
    assert tag in ('cal10','calx','submit')
    assert all(has('pilot',i) for i in (35,44,53))
    if tag!='cal10':assert all(has('cal10',i) for i in G)
    if tag=='submit':assert all(has('calx',i) for i in G)
    names=['plan.md','rules.json','batch.py','run.py','models.py','choices.py','calibrate.py']
    if tag=='submit':names.append('submit.py')
    pins={n:sha(W/n) for n in names}
    start=time.perf_counter()
    done=[g for g in G if has(tag,g) or (tag=='design' and g in (35,44,53))]
    todo=[g for g in G if g not in done]
    running={}
    status=dict(stage=tag,start=stamp(),pins=pins,reuse=done,peak_combined_mib=0,exit={},seconds=0)
    record=W/'logs'/('batch_'+tag+'_'+datetime.datetime.now().strftime('%H%M%S_%f')+'.json')
    limit=4 if tag!='submit' else 2
    try:
        while todo or running:
            while todo and len(running)<limit and psutil.virtual_memory().available>1600*2**20:
                g=todo.pop(0)
                proc=subprocess.Popen([sys.executable,'-I','-B',str(W/'run.py'),tag,str(g)],cwd=W,
                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                running[g]=proc
            time.sleep(.4)
            used=0
            for g,p in list(running.items()):
                rc=p.poll()
                if rc is None:
                    try:
                        x=psutil.Process(p.pid)
                        used+=sum(y.memory_info().rss for y in [x]+x.children())
                    except psutil.Error:pass
                    continue
                status['exit'][g]=rc
                del running[g]
            status['peak_combined_mib']=max(status['peak_combined_mib'],used/2**20)
            assert used<10240*2**20 and time.perf_counter()-start<5400
        assert all(v==0 for v in status['exit'].values())
        assert all(sha(W/n)==h for n,h in pins.items())
        status['ok']=True
    finally:
        for p in running.values():
            if p.poll() is None:p.terminate()
        status.update(end=stamp(),seconds=time.perf_counter()-start)
        with record.open('x') as f:json.dump(status,f,indent=2)
        print(tag,round(status['seconds'],2),status['peak_combined_mib'],flush=True)
