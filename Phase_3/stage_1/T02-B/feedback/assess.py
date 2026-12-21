"""Post-disclosure development checks. Never an independent blind verification."""
from scenarios import *
from score import rows,frozen,third
import pandas as pd
def append_record(file,event):
    with path(H/'holdout'/file).open('x',encoding='utf8') as f:
        json.dump(event,f,indent=2,ensure_ascii=False)
        f.flush();os.fsync(f.fileno())
    return hashfile(H/'holdout'/file)
def verify_sub():
    sub=obj(H/'predictions/index.json')
    need(sub['code']==code() and hashfile(H/'observed/index.json')==sub['observations'],'sensitivity binding')
    need(sub['original']==hashfile('submitted/index.json')==ROOT_SHA and len(frozen())==136,'v1.1')
    need(len(sub['files'])==72 and len(sub['thresholds'])==36,'counts')
    for k,v in sub['files'].items():need(hashfile(k)==v,k)
    for g,x,key,noise in batches():
        for mode in STRATEGIES:
            f='feedback/predictions/'+key+'_'+mode+'.npz'
            need(f in sub['files'],f)
            v=data(f);th=sub['thresholds'][g+'_'+noise+'_'+mode]
            if key.endswith('_cal'):need(len(v['score'])==512 and np.sort(v['score'])[487]==th,'threshold')
            need(np.array_equal(v['alarm'],(v['score']>th)&(v['gap']>tau(v['d0']))),'alarm')
    return sub
def main():
    sub=verify_sub()
    digest=hashfile(H/'predictions/index.json')
    chain=obj(H/'events.json')['events']
    prev=None
    for j,event in enumerate(chain):
        filename=['01_first.json','02_repair.json'][j]
        prior=dict(reconstructed=True,event=event,previous_sha=prev)
        prev=append_record(filename,prior)
    event=dict(version='supplement',purpose='post-disclosure sensitivity only',submitted=sub['submitted'],
               index_sha=digest,verified_before_open=now(),files=len(sub['files']),previous_sha=prev)
    need(chain[-1]['score_end']<event['submitted']<event['verified_before_open'],'timing')
    append_record('03_sensitivity.json',event)
    checks=[];dfs=[]
    for g in G:
        x=trusted(g);s=third(g,x,checks)
        for key in names(g)[3::2]:
            ns,n=spec(key,x)
            y=data('private/'+key+'.npz');z=receive(key,x)
            req=requests(key)['shared']
            for mode in STRATEGIES:
                f=H/'predictions'/(key+'_'+mode+'.npz')
                df=rows(g,key,mode,f,x,y,s,req,z)
                need(len(df)==len(z) and (df.trigger==(df.action>=0)).all(),'trigger')
                dfs.append(df)
            print(key,flush=True)
    frame=pd.concat(dfs,ignore_index=True)
    need(len(frame)==239616 and not frame.failed.sum(),'new case denominator')
    frame.to_csv(H/'cases.csv.gz',index=False,compression=dict(method='gzip',compresslevel=2))
    table(H/'third_control.csv',checks)
    need(hashfile(H/'predictions/index.json')==digest,'submission unchanged')
    return dict(rows=len(frame),digest=hashfile(H/'cases.csv.gz'),index=digest)
