"""Read-only by default. Verify pre-review release, audit receipts and compact comparison."""
from pathlib import Path
import csv,json,hashlib,sys,io
K=Path(__file__).resolve().parent
B=K.parent
R=K/'records'
NAMES=['forecast_233932_360723','compare_234339_163225','versions_234200_941618','draws_234204_500759','exceptions_234206_639464']
def expect(cond,name):
    if not cond:raise ValueError(str(name))
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def receipt(folder,failed=False):
    job=json.loads((folder/'process.json').read_bytes())
    expect(job['ok']!=failed,folder)
    old={'run_check.py':'launcher_before.py.txt','rebuild.py':'rebuild_before.py.txt'}
    for f,h in job['sources'].items():
        path=folder/old[f] if failed and f in old else K/f
        expect(sha(path)==h,path)
    for f,h in job.get('outputs',{}).items():expect(sha(folder/f)==h,f)
    expect(sha(folder/'access.csv')==job['access_sha256'],folder)
    log=read(folder/'access.csv')
    expect(len(log)==job['events'] and sum(a['allowed']=='0' for a in log)==job['blocked'],folder)
    if failed:
        expect('random_shared' in job['error'] and all('nul' in a['path'] for a in log if a['allowed']=='0'),folder)
        return
    expect(job['blocked']==0 and all(p['num_threads']==1 for p in job['before']+job['after']),folder)
    if job['stage']=='forecast':
        expect(not any(a['path'].startswith(('private/','submitted/','feedback/predictions/','analysis/','cases.','history/')) for a in log),folder)
    if job['stage']=='compare':
        expect(job['forecast']==NAMES[0] and sha(R/NAMES[0]/'process.json')==job['forecast_receipt'],folder)
    return job['result']
def summary():
    decisions=read(R/NAMES[1]/'decisions.csv')
    bykey={(x['batch'],x['method'],x['scope']):x for x in decisions}
    expect(len(decisions)==len(bykey)==168,'decision groups')
    rows=[]
    for (batch,method,s),row in bykey.items():
        if s=='healthy':continue
        g,ns,_=batch.split('_')
        health=bykey[(batch,method,'healthy')]
        ref=bykey[(batch,'A',s)]
        version='1.0' if method=='v10_pick' else '1.1' if method in ('A','pick','random','repeat') else 'supplement'
        metrics=['n','trigger','alarm','hit','top_hit','wrong','refused']
        expect(health['n']=='512' and row['trigger']==ref['trigger'] and row['n']==ref['n'],(batch,method))
        rows.append(dict(graph=g,noise=ns,scope=s,version=version,method=method,
                    **{k:row[k] for k in metrics},top_net_vs_A=int(row['top_hit'])-int(ref['top_hit']),
                    hit_net_vs_A=int(row['hit'])-int(ref['hit']),healthy_trigger=health['trigger'],
                    false_alarm=health['alarm'],health_n=health['n'],disagreements=row['disagreements']))
    text=io.StringIO(newline='')
    tab=csv.DictWriter(text,list(rows[0]))
    tab.writeheader()
    tab.writerows(rows)
    return text.getvalue().encode('utf-8-sig')
def main():
    manifest=K/'pre_KR_manifest.csv'
    expect(sha(manifest)=='b0328110f826f804d963060846017fd279a99698f8512ff20d67fb9e6804f9bc','old manifest')
    old=read(manifest)
    expect(len(old)==611,'old files')
    for a in old:
        f=B/a['relative']
        expect(f.stat().st_size==int(a['bytes']) and sha(f)==a['sha256'],a['relative'])
    receipt(R/'forecast_233910_598355',True)
    fit,comp,versions,draws,exceptions=[receipt(R/name) for name in NAMES]
    expect(fit['rows']==372736 and comp['all_rows']==401408 and comp['supplement']==239616,'denominator')
    expect(versions['batches']==dict(identical=128,timing=4,actions=4) and versions['thresholds']==56,'version')
    expect(versions['eval_action_changes']==43 and versions['changed_hit_rows']==[519,2499],'changes')
    expect(draws['mismatches']==0 and draws['reply_batches']==120 and exceptions['misses']==309877,'packet')
    expect(all(int(a['disagreements'])==0 for name in ('pointwise','decisions','summary_checks')
               for a in read(R/NAMES[1]/(name+'.csv'))),'comparison')
    data=summary()
    if sys.argv[1:]==['--create']:
        with (K/'comparison.csv').open('xb') as f:f.write(data)
    expect((K/'comparison.csv').read_bytes()==data,'comparison.csv')
    print('Verified 611 original files, 5 successful processes, 1 recorded failed preflight, 112 prediction batches, 1144 summary rows.')
if __name__=='__main__':main()
