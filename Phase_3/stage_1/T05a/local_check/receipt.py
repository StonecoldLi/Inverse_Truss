"""Check the recorded run.py sessions only. Writes to stdout. Redirect to a separate file for a dated snapshot."""
import csv,hashlib,json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(newline='')
w=csv.writer(sys.stdout)
w.writerow(('session','operation','ok','seconds','python_peak_MiB','mapdl_seconds','events','blocked','max_threads','session_sha256','access_sha256','error'))
for f in sorted((root/'logs').glob('*/session.json')):
    a=f.read_bytes()
    r=json.loads(a)
    b=(f.parent/'access.csv').read_bytes()
    assert hashlib.sha256(b).hexdigest()==r['access_sha']
    events=list(csv.DictReader(b.decode('utf8').splitlines()))
    assert sum(x['allowed']!='1' for x in events)==r['blocked']==0
    for v in events:
        if v['mode']=='w':assert v['path'].startswith('Phase_3/stage_1/T05a/local_check/')
    t=max(p['num_threads'] for field in ['threads','threads_end'] for p in r[field])
    assert t==1
    if r.get('external'):assert r['released'] and r['exit']==0
    w.writerow((f.parent.name,r['command'][-1],int(r['ok']),r['seconds'],r['peak_MiB'],r.get('mapdl_seconds',''),
        len(events),r['blocked'],t,hashlib.sha256(a).hexdigest(),r['access_sha'],r.get('error','').strip().split('\n')[-1]))
