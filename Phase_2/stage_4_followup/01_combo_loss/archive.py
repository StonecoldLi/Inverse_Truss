from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from measures import *
def archived():
    models=[r for r in read(S/'07/models.csv') if r['mode']=='fixed']
    assert len(models)==27 and all(int(r['step'])==20000 for r in models)
    index={(r['tag'],r['id']):r for r in read(DEV/'prediction_files.csv')}
    def get(t,x,Y):
        ref=exact(x);assert max(relative(a,b) for a,b in zip(ref,Y))<1e-9
        yield 'FE',0,Y
        for w in models:
            fid=w['id'];r=index[t,fid]
            assert r['success']==r['n']=='54'
            a=load(DEV/'predictions'/t/(fid+'.npz'),r['sha'])
            yield w['arm'],int(w['seed']),vals(a)
    return get
if __name__=='__main__':
    run_score(BASE,archived())
