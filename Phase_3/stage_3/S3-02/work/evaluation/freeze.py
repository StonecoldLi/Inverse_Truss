"""Verify raw submissions, calibrate in isolation, freeze thresholded lists before grading."""
import csv,io,json,sys,os,subprocess
from pathlib import Path
from hashlib import sha256
from datetime import datetime
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
E=Path(__file__).resolve().parent
D=E.parent
sys.path.insert(0,str(D))
from scorer import release
from check_input import verify_all
from pilot import csvbytes,encode,keep,now,check,sha,rel,CREATE
ANCHOR='01b80b22106da03ecdc905bdd7aa3c9f064b327f4744a7600e21fe3bd1942d42'

def verified(log):
    def take(path,h):
        data=path.read_bytes()
        check(h==sha(data),str(path))
        log.append(dict(at=now(),role='evaluator',source=rel(path),sha256=h,fields='verify receipt',decision='allow'))
        return data
    keys=json.loads(take(E/'key_receipt.json',ANCHOR))
    meta=json.loads(take(E/'receipt.json',keys['receipt']))
    check(meta['issues']==0 and not meta['finish']['denied'],'hold')
    for name,h in meta['hashes'].items():
        data=take(E/name,h)
        if name=='submission.jsonl':
            rows=[json.loads(z) for z in data.splitlines()]
            scores={r['token']:r for r in rows}
        if name=='access.csv':
            for event in csv.DictReader(data.decode('utf-8-sig').splitlines()):
                if event['role']=='version':
                    check(sha((D.parents[3]/event['path']).read_bytes())==event['sha256'],'frozen code')
    raw=take(E/'truth.csv',keys['truth'])
    log[-1]['fields']='evaluation roster, branch and member keys; never sent to calibration or inference'
    roster=list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
    check(len(roster)==len(scores)==len(rows)==len({r['token'] for r in roster})==620,'roster')
    check(all(r['token'] in scores and scores[r['token']]['M']==int(r['M']) and
              scores[r['token']]['layout']==r['layout'] for r in roster),'membership')
    check(len({(r['branch'],r['index']) for r in roster})==220,'stream size')
    for r in roster:
        check((r['kind'],r['branch']) in {('cal','11'),('health','12'),('cont','13'),('disc','13')},'streams')
    return scores,roster

def scopes(r):
    if r['layout']!='xyz_all': yield 'dev30'
    if int(r['g'])<=34: yield 'C1'

def main():
    log=[]
    scores,roster=verified(log)
    verify_all(scores,E/'logweights.npz')
    cols={}
    for r in roster:
        if r['kind']!='cal': continue
        for scope in scopes(r):
            for m in 'ABC':
                cols.setdefault((scope,r['layout'],m),[]).append(scores[r['token']]['pred'][m]['score'])
    raw=encode(list(cols.values()))
    labels=['scope','layout','method']
    log.append(dict(at=now(),role='calibrator',source='stdin',sha256=sha(raw),
                    fields='15 ordered healthy score vectors only',decision='allow'))
    proc=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(E/'calibration.py')],input=raw,stdout=-1,check=True)
    cuts=dict(zip(cols,json.loads(proc.stdout)))
    cutrows=[dict(zip(labels,key),**cut) for key,cut in cuts.items()]
    data=[]
    for r in roster:
        if r['kind']=='cal': continue
        for scope in scopes(r):
            for m,s in scores[r['token']]['pred'].items():
                cut=cuts[scope,r['layout'],m]['tau']
                state=release(s,cut)
                data.append(dict(scope=scope,token=r['token'],layout=r['layout'],method=m,cut=cut,
                                 score=s['score'],**state))
    check(len(data)==3*(2*(90+80)+3*(30+40)),'test row count')
    hashes={}
    for file,b in [('thresholds.csv',csvbytes(cutrows)),('official.jsonl',b''.join(map(encode,data)))]:
        hashes[file]=keep(E/file,b)
        log.append(dict(at=now(),role='postprocess',source=rel(E/file),sha256=hashes[file],fields='all frozen',decision='allow'))
    for fn in ['calibration.py','freeze.py','pilot.py','check_input.py','../scorer.py']:
        hashes[fn]=sha((E/fn).read_bytes())
    if CREATE:
        hashes['freeze_access.csv']=keep(E/'freeze_access.csv',csvbytes(log))
        keep(E/'official_receipt.json',encode(dict(at=now(),prior=ANCHOR,files=hashes)))
    else:
        note=json.loads((E/'official_receipt.json').read_bytes())
        check(all(note['files'][k]==v for k,v in hashes.items()),'changed')
    print('frozen thresholds',len(cutrows),'outputs',len(data))
if __name__=='__main__': main()
