"""Regression of the new difference-only physical input path against immutable estimates."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from auditlog import measured
from common import *

def check():
    import numpy as np
    permitted={'common.py','initial.py','advanced.py','observations.py','delta_pins.json','pins.json','evaluation/submission.json','.'}
    permitted.update(folder+'/'+g+'.npz' for g in ids() for folder in ('c10','a0','nn','registry','replay'))
    permitted.update('adv/'+g+'.npz' for g in ids(25))
    def guard(event,args):
        if event not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if not p.is_relative_to(ROOT):return
        k=p.relative_to(D).as_posix()
        if k.startswith('revision/logs/') or k in ('revision','revision/logs','revision/physics.csv'):return
        need(k in permitted or k.startswith('__pycache__/'),k)
        need(event!='open' or not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC),k)
    sys.addaudithook(guard)
    import initial,advanced
    from observations import inference
    submission=obj('evaluation/submission.json')
    pins=obj('delta_pins.json')
    need(submission['inputs']==pins['raw_pin']==hashfile('pins.json'),'lineage')
    out=[]
    def compare(g,m,q,ref):
        for k,v in q.items():
            if k not in ('ms','d'):need(np.array_equal(v,ref[k]),(g,m,k))
        gap=abs(q['d']-ref['d'])
        need(np.array_equal(q['d'],np.clip(ref['d'],0.,.8)) and gap.max()<=np.spacing(.8),(g,m,'degree'))
        out.append(dict(g=g,method=m,rows=len(q['score']),score_top_group_diff=0,
                        d_values_rounded=int((gap>0).sum()),max_d_difference=gap.max()))
    for g in ids():
        f=g+'.npz'
        for root in ['registry','replay','nn','a0','c10']+(['adv'] if int(g)<25 else []):
            key=root+'/'+f
            digest=pins['files'][key] if root in ('registry','replay') else submission['files'][key]
            need(hashfile(key)==digest,key)
        x=load('registry/'+f)
        v=inference(g,x)
        with np.load('nn/'+f,allow_pickle=False) as z:logits=z['B_logits'].astype(float)
        for m,screen in [('a0',None),('c10',logits)]:
            compare(g,m,initial.graph_fit(g,x,v,screen),load(m+'/'+f))
        if int(g)<25:
            x=advanced.load('registry/'+f)
            delta,s=advanced.observations(g,x)
            need((s==s[0]).all(),'one scale for training graph')
            block=max(1,20000//len(x['rho']))
            blocks=[advanced.fit1(x,delta[i:i+block],s[0]) for i in range(0,len(delta),block)]
            compare(g,'a1',{k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]},load('adv/'+f))
    table('revision/physics.csv',out)
    return {'files':len(out),'rows':sum(r['rows'] for r in out),'max_d_diff':max(r['max_d_difference'] for r in out),
            'sources':{p:hashfile(p) for p in ('initial.py','advanced.py','observations.py')}}
if __name__=='__main__':measured('physics',check)
