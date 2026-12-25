"""Read-only S2-05 1.0.0 verification. Standard library only."""
import hashlib,csv,sys,json,re
from pathlib import Path
W=Path(__file__).resolve().parent
ROOT=W.parents[3]
def require(ok,label):
    if not ok:raise ValueError(str(label))
def rows(name):
    with (W/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(name):return json.loads((W/name).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe(name):
    require(name and not any(x in name.lower() for x in ('..',':','\\','lock','sealed','reserved','终测','封存','预留')),name)
def main():
    require(sys.flags.isolated and sys.dont_write_bytecode,'run python -I -B verify.py')
    digest={}
    for q in rows('manifest.csv'):
        name=q['file'];safe(name);p=W/name
        require(p.is_relative_to(W) and p.resolve()==p and p not in digest and p.is_file(),p)
        require(p.stat().st_size==int(q['bytes']) and sha(p)==q['sha256'],p)
        digest[p]=q['sha256']
    require(set(digest)|{W/'manifest.csv'}=={p for p in W.rglob('*') if p.is_file()},'inventory')
    package=obj('package.json')
    for r in rows('sources.csv'):
        name=r['path'];safe(name);p=ROOT/name
        require(p.is_relative_to(ROOT) and p.resolve()==p and p not in digest,p)
        if r['use']=='tracker_before':
            require(name==package['tracker']['path'] and r['sha256']==package['tracker']['before'],name)
        else:
            require(p.stat().st_size==int(r['size']) and sha(p)==r['sha256'],name)
        digest[p]=r['sha256']
    for f in ['README.md','reproduction.md']:
        for link in re.findall(r'\]\(([^)]+)\)',(W/f).read_text(encoding='utf8')):
            require((W/link).resolve().is_relative_to(W) and (W/link).is_file(),link)
    successful={};failed=[]
    for path in sorted((W/'logs').glob('*.json')):
        data=obj(path);label=data['phase']
        if data['ok']:
            require(label not in successful and not data['error'],path)
            successful[label]=data
        else:
            failed.append(path.name)
            require(label=='audit' and not data['outputs'] and 'FileNotFoundError' in data['error'],path)
        require(data['seconds']<1800 and data['peak_mib']<4096,path)
        for key in ['before','after']:
            a=data[key]
            require(any(x['user_api']=='blas' for x in a) and all(x['num_threads']==1 for x in a),path)
        for k,v in data['inputs'].items():
            p=ROOT/k
            if not data['ok'] and p==W/'audit.py':p=W/'logs/audit_initial.py.txt'
            require(digest.get(p)==v,(path,k))
        for k,v in data['outputs'].items():require(digest.get(W/k)==v,(path,k))
        table=path.with_suffix('.csv')
        require(digest[table]==data['access_sha'],table)
        access=rows(table)
        require(all(q['allowed']=='1' and int(q['count'])>0 and q['action'] in ('r','w') for q in access),path)
        require({ROOT/q['path'] for q in access if q['action']=='w'}=={W/k for k in data['outputs']},path)
        if data['ok']:require({q['path'] for q in access if q['action']=='r'}==set(data['inputs']),path)
    require(set(successful)==set('pilot design cal nullscreen nullcheck ocal freeze synth screening grantG grantV answer opred submit score audit'.split()),'workflow')
    require(len(failed)==1,'archived attempt')
    for k,dkey in [('frozen','rules'),('source_commit','files'),('screen_commit','files'),('G_commit','files'),('V_commit','files'),('submission','files'),('score_receipt','files')]:
        for name,h in obj(k+'.json')[dkey].items():require(digest[W/name]==h,(k,name))
    for f,step in [('frozen','synth'),('screen_commit','grantG'),('G_commit','grantV'),('V_commit','answer'),('submission','score')]:
        require(obj(f+'.json')['at']<successful[step]['start'],f)
    for w,n in [('screening',8064),('answer',6720),('opred',8064)]:
        d=obj(w+'_worker.json')
        require(d['packets']==n and d['peak_mib']<4096 and all(x['num_threads']==1 for x in d['before']+d['after']),w)
        require(all('/private/' not in k for k in successful[w]['inputs']),w)
    for k,n in obj('score_receipt.json')['rows'].items():require(len(rows(k))==n,k)
    base={(q['layout'],q['method'],q['scope']):q for q in rows('screen.csv')}
    require(len(base)==77,'summary')
    for q in base.values():
        n={'all':1344,'targets':1008,'bent':672}.get(q['scope'],336)
        require(int(q['n'])==n and int(q['failed'])==0 and int(q['absent'])==0,q)
    for k,p,b,t,h in [('Z72',61,16,109,22),('D24',42,9,72,23)]:
        require(int(base[k,'node','B']['prehit'])==p and int(base[k,'local','B']['joint3'])==b,k)
        require(int(base[k,'local','bent']['joint3'])==t and int(base[k,'local','H']['alarm'])==h,k)
    for q in rows('budget.csv'):
        n=864 if q['layout']=='X72' else 456 if q['method']=='local' else 288
        require(int(q['max_reads'])==n and int(q['over_budget'])==(1344 if n>488 else 0),q)
    for q in rows('null_check.csv'):require(int(q['n'])==10000 and int(q['revoked'])==0,q)
    v=obj('verification.json')
    require(v['screen_rows']==8064 and v['probes']==20160 and not v['screen_mismatches'],'crosscheck')
    print(f"PASS | S2-05 1.0.0 | {len(rows('manifest.csv'))+1} files | {len(successful)} successful phases | {len(failed)} archived audit error | {v['scored']} core records | 8064 optical records")
if __name__=='__main__':main()
