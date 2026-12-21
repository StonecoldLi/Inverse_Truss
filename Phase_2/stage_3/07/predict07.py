"""Input-only prediction. No reference model or target APIs called here."""
from common07 import *
import model03 as b
import hard06 as hard
def snapshot():
    weights={}
    for w in read(R/'models.csv'):
        if w['weight'] in weights:continue
        src=S/w['source']
        assert sha(src)==w['sha']
        with np.load(src,allow_pickle=False) as z:
            j=int(w['step'])//100-1
            W=[z['w'+i][j].copy() for i in w['indices'].split()]
        assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in W)
        weights[w['weight']]=W
    assert len(weights)==43
    return weights
def run(d):
    D=stage(d);assert not (D/'locked.json').exists() and not (D/'reference_checks.csv').exists()
    weights=snapshot();ws=read(R/'models.csv')
    failures=[];summary=[];plan=[];catalog=spec(d)
    for i,r in enumerate(book(d)):
        t=r['tag'];x=inputs(D,r);F=x.pop('F');G=b.graph(x);L=b.features(x,F)
        section=['seen' if r['role']=='seen' else 'aux' if catalog[k]['group']=='aux' else 'main' for k in r['keys'].split()]
        files={}
        for w in ws:
            a=w['arm'];fid=w['id']
            if fid not in files:
                p=D/'predictions'/t/(fid+'.npz')
                if not p.is_file():
                    W=weights[w['weight']]
                    if a in ('hard','energy','balance'):P=hard.predict(x,G,F,W,L[0])[0]
                    elif a=='recovered':
                        u=load(files[w['weight']][0])['u']
                        P=b.o.recover(x,x['E_Pa']*x['area_m2']/x['length_m'],F,u)[0]
                    else:P=b.prediction(x,G,F,W,features0=L)
                    pack(p,**dict(zip(Q,P)))
                else:P=list(load(p).values())
                assert [v.shape for v in P]==[(len(F),len(x[k])) for k in ('free','connectivity','fixed')]
                ok=np.stack([np.isfinite(v).all(1) for v in P]).all(0)
                files[fid]=(p,sha(p),ok)
                summary.append(dict(tag=t,id=fid,sha=files[fid][1],input=r['sha'],n=len(F),success=ok.sum()))
            ok=files[fid][2]
            for j,k in enumerate(r['keys'].split()):
                z=dict(tag=t,section=section[j],key=k,arm=a,seed=w['seed'],mode=w['mode'],step=w['step'],
                       id=fid,offset=j,valid=int(ok[j]))
                plan.append(z)
                if not ok[j]:failures.append(dict(z,reason='nonfinite'))
        assert len(files)==48
        if i%5==0:print(d,i,t,flush=True)
    fields=list(plan[0])+['reason']
    counts={}
    for part,n in [('main',1500 if d=='dev' else 3000),('aux',120 if d=='dev' else 240),('seen',0 if d=='dev' else 36)]:
        rows=[q for q in plan if q['section']==part]
        assert len(rows)==54*n
        if n:
            assert all(v==n for v in Counter((q['arm'],q['mode'],q['seed']) for q in rows).values())
            table(D/(part+'_predictions.csv'),rows)
        counts[part]=n
        table(D/(part+'_failures.csv'),(q for q in failures if q['section']==part),fields)
    if d=='dev':
        # Route non-X Y loads as a mock third ledger only. They stay counted once, in development.
        first={next(a['tag'] for a in book(d) if a['family']==f and a['scale']==s) for f,s in product(('C1','C2','F1'),('S1','S2','S3'))}
        sim=[dict(q,section='mock_reuse_Y') for q in plan if q['tag'] in first and q['key'].startswith('Y_')]
        assert len(sim)==54*36
        table(D/'mock_seen_Y.csv',sim)
    table(D/'failures.csv',failures,fields);table(D/'prediction_files.csv',summary)
    dump(D/'locked.json',dict(counts=counts,logical=len(plan),unique_vectors=sum(q['n'] for q in summary),
             failures=len(failures),models=sha(R/'models.csv'),files={p.name:sha(p) for p in D.glob('*.csv')},locked=time.time()))
if __name__=='__main__':run(sys.argv[1])
