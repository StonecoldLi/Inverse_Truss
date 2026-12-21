"""Read-only release cross-check. No FE archives or sibling projects required."""
from pathlib import Path
import os,sys
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path[:0]=[str(HERE),str(P)]
def guard(event,args):
    if event not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(str,bytes,os.PathLike)):return
    f=Path(os.path.abspath(os.fsdecode(args[0])))
    if f.is_relative_to(P.parents[2]) and not f.is_relative_to(P):raise PermissionError(f)
    if event=='open' and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):raise PermissionError(f)
sys.addaudithook(guard)
from run import *
import numpy as np
import pandas as pd
import score
from assess import verify_sub

def records():
    rec=obj('validation/holdout_open.json')
    verified=obj('feedback/verification.json')
    need(rec['events']==verified['events'] and len(rec['receipts'])==len(rec['events'])==3,'event list')
    prev=None
    for j,(k,e) in enumerate(zip(rec['receipts'],rec['events'])):
        v=obj(k)
        origin=v['event'] if j<2 else v
        need(all(e[q]==h for q,h in origin.items()),k)
        need(v['previous_sha']==prev and e['submitted']<e['verified_before_open']<min(e['first_logged_input_open'].values()),k)
        prev=hashfile(k)
    need(prev==rec['last_sha']==verified['last_sha'],'head')
    old=read('feedback/original/manifest.csv')
    need(len(old)==346 and hashfile('feedback/original/manifest.csv')=='e2f1d564157564a92eac9ffdba3d2dda73f9e077d8131cb4bf51ea86669c13d7','original inventory')
    changed=set()
    for row in old:
        k=row['relative']
        if hashfile(k)!=row['sha256']:
            changed.add(k)
            need(hashfile('feedback/original/'+k)==row['sha256'],k)
    need(changed=={'README.md','correction.md','operations.md','score.py','validation/holdout_open.json'},changed)
    try:score.main()
    except FileExistsError as ex:need('Existing holdout history' in str(ex),'unexpected failure')
    else:raise RuntimeError('existing receipts unprotected')
    sub=verify_sub()
    need(hashfile('submitted/index.json')==rec['index_sha']==sub['original'] and rec['files']==136,'original submission')
    need(hashfile('feedback/predictions/index.json')==rec['events'][-1]['index_sha'],'new submission')
    need(hashfile('feedback/cases.csv.gz')==verified['cases'] and hashfile('validation/third.csv')==verified['original_control'],'control')
    need(sum(int(q['direct_n']) for q in read('validation/third.csv'))==72,'direct solves')
    need(all(int(q['passed'])==1 for q in read('feedback/main_check.csv')+read('feedback/threshold_check.csv')),'checks')
    for row in read('feedback/replay_checks.csv'):
        need(hashfile(row['file'])==row['original'] and hashfile('feedback/replay/'+row['file'])==row['replay'] and int(row['without_pdf_timestamp']),'replay')
    print('Original files 346/346 (341 in place, 5 in original/). Event chain 3/3. Duplicate score blocked.')
def errors():
    def df(f,cols):
        return pd.read_csv(P/f,usecols=cols,encoding='utf-8-sig',float_precision='round_trip')
    key=['graph','noise','row']
    obs=['third_total_mm','third_delta_mm','healthy_total_error_mm','healthy_delta_error_mm']
    pred=['predicted_total_error_mm','predicted_delta_error_mm']
    fields=key+obs+pred+['best','estimate']
    a=df('feedback/cases.csv.gz',fields+['issued','improved','hit','member','d'])
    b=df('cases.csv',fields+['method'])
    b=b[b.noise.isin(['main','fixed'])]
    need(len(a)==239616 and len(a.drop_duplicates(key))==26624,'counts')
    ref=b[b.method=='A'].set_index(key)
    need(np.array_equal(a[obs].values,ref.loc[pd.MultiIndex.from_frame(a[key]),obs].values),'reference norms')
    need(np.allclose(a[pred[0]],a[pred[1]],atol=1e-10,rtol=1e-10),'total vs increment')
    need(np.array_equal((a[pred[0]]<a[obs[2]])&(a[pred[1]]<a[obs[3]]),a.improved),'improvement')
    join=key+['best','estimate']
    lookup=b[join+pred].drop_duplicates()
    same=a.merge(lookup,on=join,suffixes=('','_orig'),validate='many_to_one')
    for k in pred:need(np.array_equal(same[k],same[k+'_orig']),'same predictions')
    correct=a[a.hit==1]
    for g,c in correct.groupby('graph'):
        with np.load(P/('registry/'+g+'.npz'),allow_pickle=False) as m:
            rho=c.member.map(dict(zip(m['member_ids'].astype(int),m['rho'])))
        # On the true member the difference must lie on the same rank-one curve.
        err=c.third_delta_mm*abs(c.estimate-c.d)/(c.d*(1-rho*c.estimate))
        need(np.allclose(err,c.predicted_delta_error_mm,rtol=1e-10,atol=1e-10),'correct member curve')
    print('Rows',len(a),'unchanged reference norms. Exact old predictions',len(same),'including issued',same.issued.sum(),'curve checks',len(correct))
if __name__=='__main__':
    records()
    errors()
