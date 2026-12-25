"""S3-02. Read-only evaluator check of the 1.0 frozen packet. No pilot runner or solver."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import threadpoolctl
from accounting import freeze, score, summary, keyed
from gate import inspect, check_cut, require

D=Path(__file__).resolve().parent
W=D.parent
E=W/'evaluation'
PIN='01a4798e2f1bb7a8b9a0eb690c22371787c051220133414716eb4522e2a64835'
METHODS='ABC'


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Evidence:
    def __init__(self):
        raw=(W/'delivery.sha256').read_bytes()
        require(sha(raw)==PIN,'source manifest')
        self.files=dict(line.split('  ',1)[::-1] for line in raw.decode().splitlines())
        self.access=[]

    def read(self,name,phase,fields):
        path='evaluation/'+name
        require(path in self.files,'not a frozen packet')
        raw=(E/name).read_bytes()
        require(sha(raw)==self.files[path],path)
        self.access.append(dict(phase=phase,source=path,fields=fields,sha256=sha(raw)))
        return raw

    def table(self,name,phase,fields):
        return list(csv.DictReader(io.StringIO(self.read(name,phase,fields).decode('utf-8-sig'))))

    def packets(self):
        raw=self.read('receipt.json','pin','hashes,issues,finish')
        key=self.read('key_receipt.json','pin','receipt,truth')
        off=self.read('official_receipt.json','pin','prior,files')
        a,b,c=map(json.loads,(raw,key,off))
        require(sha(raw)==b['receipt'] and sha(key)==c['prior'] and a['issues']==0
                and not a['finish']['denied'],'prior chain')
        for name,h in [('truth.csv',b['truth']),*[(x,a['hashes'][x]) for x in
                      ('submission.jsonl','logweights.npz','failures.csv')],
                      *[(x,c['files'][x]) for x in ('thresholds.csv','official.jsonl')]]:
            require(self.files['evaluation/'+name]==h,name)
        require(not self.table('failures.csv','pin','all'),'unexpected original failure')
        rows=[json.loads(x) for x in self.read('submission.jsonl','precheck','offset,M,token,layout,pred').splitlines()]
        keys=keyed(rows)
        require(len(keys)==620,'input size')
        with np.load(io.BytesIO(self.read('logweights.npz','precheck','A,B,C')),allow_pickle=False) as archive:
            arrays={m:archive[m] for m in METHODS}
        checked={}
        offset=0
        for t,row in keys.items():
            require(row['offset']==offset,'offset')
            end=offset+row['M']
            for m in METHODS:
                checked[t,m]=inspect(row['pred'][m],arrays[m][offset:end],row['M'])
            offset=end
        require(offset==1109600 and all(len(a)==offset for a in arrays.values()),'candidate positions')
        return keys,checked


def audit():
    src=Evidence()
    keys,p=src.packets()
    # Read only roster fields into the release pass. The old truth file is already
    # committed. Neither labels nor a generator are inputs to the gate.
    reg=keyed([{k:r[k] for k in ('token','layout','g','M','branch')} for r in
                src.table('truth.csv','roster','token,layout,g,M,branch')])
    require(reg.keys()==keys.keys() and all(int(r['M'])==keys[t]['M'] and r['layout']==keys[t]['layout']
            and r['branch'] in ('11','12','13') for t,r in reg.items()),'independent membership')
    release={}
    for line in src.read('official.jsonl','release','frozen publications').splitlines():
        a=json.loads(line)
        k=a['scope'],a['method'],a['token']
        require(k not in release,'duplicate decision')
        release[k]=a
    cuts=src.table('thresholds.csv','calibration audit','scope,layout,method,rank,n,equal,above,tau')
    require(len(cuts)==15 and len(release)==1650,'original denominator')
    batches=[]
    seen=set()
    used=set()
    for x in cuts:
        scope,m,l=x['scope'],x['method'],x['layout']
        require((scope,l,m) not in seen and m in tuple(METHODS) and
                (scope=='C1' or (scope=='dev30' and l!='xyz_all')),'config')
        seen.add((scope,l,m))
        tokens=[t for t,r in reg.items() if r['layout']==l and (scope=='dev30' or int(r['g'])<=34)]
        cal=[t for t in tokens if reg[t]['branch']=='11']
        test=[t for t in tokens if reg[t]['branch']!='11']
        require((len(cal),len(test))==((90,170) if scope=='dev30' else (30,70)),'split')
        frozen={k:int(x[k]) for k in ('rank','n','equal','above')}
        tau=frozen['tau']=float(x['tau'])
        alt=check_cut([p[t,m] for t in cal],frozen)
        roster,attempts,receipts=[],[],[]
        for t in test:
            r=reg[t]
            item=release.pop((scope,m,t))
            require(item['score']==p[t,m].submitted and item['cut']==tau and item['layout']==l
                    and item['status']=='ok','old publication')
            roster.append(dict(token=t,M=int(r['M']),g=int(r['g'])))
            attempts.append(dict(token=t,packet=p[t,m]))
            # Zero is the number of new measurements requested by this archive check.
            # The original pilot did not provide general staged-failure receipts.
            receipts.append(dict(token=t,receipt='1.0/official.jsonl/'+scope+'/'+m+'/'+t,stage='post',
                confirmed=item['alarm'],status='ok',allow_write=True,write_known=True,
                reason='',budget_used=0,published=item))
        blob,h=freeze('/'.join(('02pilot1',scope,l,m)),roster,attempts,receipts,tau)
        require(not any(a['hold'] for a in blob['rows']),'pause affected config')
        nearest=min(test,key=lambda t:abs(p[t,m].submitted-tau))
        result=dict(scope=scope,layout=l,method=m,cal_n=len(cal),rank=frozen['rank'],
                    equal=frozen['equal'],above=frozen['above'],tau=tau,fsum_pivot_delta=alt-tau,
                    test_n=len(test),nearest_token=nearest,min_gap=abs(p[nearest,m].submitted-tau),
                    max_test_fsum_delta=max(abs(p[t,m].submitted-p[t,m].independent) for t in test),
                    strict_flips=sum((p[t,m].submitted>tau)!=(p[t,m].independent>tau) for t in test),
                    decision_sha256=h)
        batches.append((blob,h,result))
        used.update((t,m) for t in tokens)
    require(not release and used==set(p),'unused release or packet')
    # Only after the normalized decision digests do we attach the answer fields.
    answers=keyed(src.table('truth.csv','check loss','token,member,d'))
    old={}
    for r in src.table('scored.csv','check labels','scope,method,token,pre_hit,R1,R3,L1,abs_correct'):
        k=r['scope'],r['method'],r['token']
        require(k not in old,'duplicate scored key')
        old[k]=r
    out=[]
    for blob,h,result in batches:
        labels=[]
        for r in blob['rows']:
            a=answers[r['token']]
            labels.append(dict(token=r['token'],member=int(a['member']),d=float(a['d'])))
        scored=score(blob,h,labels)
        for r in scored:
            prior=old.pop((result['scope'],result['method'],r['token']))
            for after,before in [('pre_hit','pre_hit'),('R1','R1'),('R3','R3'),
                                 ('L1','L1'),('correct_error','abs_correct')]:
                v=prior[before]
                require(r[after]==(None if not v else float(v)),'scored mismatch '+after)
        s=summary(scored)
        require(not s['hold'] and not (s['u']+s['failed']+s['missing']+s['over_budget']),'archive status')
        out.append(dict(**result,healthy=s['healthy'],damage=s['damage'],f=s['f'],u=s['u'],
                        failed=s['failed'],over_budget=s['over_budget'],holds=len(s['hold'])))
    require(not old and sum(x['strict_flips'] for x in out)==0,'unmatched score or crossing')
    facts=dict(scope='archived outputs only, no observation replay', n_vectors=len(p),
        n_different_fsum=sum(x.independent!=x.submitted for x in p.values()),
        max_different_fsum=max(abs(x.independent-x.submitted) for x in p.values()),
        n_different_canonical=sum(x.canonical!=x.submitted for x in p.values()),
        n_different_fsum_pivots=sum(x['fsum_pivot_delta']!=0 for x in out),
        min_gap={m:min(x['min_gap'] for x in out if x['method']==m) for m in METHODS},
        n_checks=sum(x['test_n'] for x in out),n_configs=len(out),reads=src.access)
    return out,facts


def main(build):
    threadpoolctl.threadpool_info()
    pools=threadpoolctl.threadpool_info()
    require(pools and all(x['num_threads']==1 for x in pools),'single-thread start')
    rows,summary_row=audit()
    after=threadpoolctl.threadpool_info()
    require(pools==after, 'thread pools changed')
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    packet={'thresholds.csv':f.getvalue().encode('utf-8-sig'),
            'archive.json':(json.dumps(summary_row,sort_keys=True,indent=2)+'\n').encode()}
    for name,data in packet.items():
        if build:
            with (D/name).open('xb') as stream:
                stream.write(data)
        require((D/name).read_bytes()==data,'archived check drift '+name)
    print('PASS 15 cut checks, 1650 published rows and losses, min gaps',summary_row['min_gap'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    main(parser.parse_args().build)
