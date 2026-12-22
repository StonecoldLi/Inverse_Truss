"""Reload each selected seed and fold. No truth access. Fully reproduce numeric columns on replay."""
from driver import *
from core import *
from single import pack,requests,table_rows
from residual import logits
def weights():
    out={};pins={}
    validate(obj('training/pre.json')['sources'])
    for s in cfg['seeds']:
        folder=Path('training')/str(s)
        d=obj(folder/'done.json');pins[str(folder/'done.json')]=sha(folder/'done.json')
        for k,v in [('weights.json','weights'),('start.json','start'),('trace.csv','trace'),('selection.csv','selection')]:
            assert sha(folder/k)==d[v]
        assert d['seed']==s
        choices=obj(folder/'start.json')['valid']
        history=list(read(folder/'selection.csv'))
        for f in range(3):
            fg=choices[str(f)]
            assert set(fg)==set(g for g,r in split.items() if int(g)>=25 and int(r['fold'])==(f+2)%3)
            h=[r for r in history if int(r['eval_fold'])==f]
            z=d['models'][str(f)]
            assert int(min(h,key=lambda r:float(r['loss']))['step'])==z['step']
            assert len(h)*250==int(h[-1]['step']) and (int(h[-1]['wait'])==8 or len(h)==40)
            w=np.array(z['weight'])
            assert hashlib.sha256(w.tobytes()).hexdigest()==z['sha']
            out[s,f]=w
    return out,pins
def forward_models(x,t,a,y,vv,prepare=0.):
    b,est,lu,lm,tm=pack(x,t,a,y)
    tac=clock();feat=feature(a,b,x['rho'],lu,lm);tm+=duration(tac)
    for (s,f),w in vv:
        tic=clock()
        v=logits(w,(feat,lm))
        yield s,f,v,est,tm+duration(tic)+prepare
def main():
    req=requests();rows=[];cost=[];W,pins=weights()
    for g in split:
        tic=clock();x=graph(g);v=load_y(g,x)
        lookup={tuple(sc):signal(x,np.sqrt(2.)*sc) for sc in (x['sigma'],np.array([.01,.01]))}
        prep=duration(tic);tic=clock()
        for j,folds in req[g].items():
            y,sc=obs(v,j);t,a=lookup[tuple(v['sigma_mm'][j])]
            vv=[((s,f),W[s,f]) for f in folds for s in cfg['seeds']]
            for name,y1 in [('R3',y),('RMask',np.zeros_like(y)),('RShuffle',controls(y,x))]:
                for s,f,lr,est,tm in forward_models(x,t,a,y1,vv):
                    z,k=actions(x,name,lr,est,tm)
                    # Learned scores are not a posterior. No second use of R in the C-type fit.
                    z['prob']=''
                    batch=[z]
                    if name=='R3':
                        batch.append(refit(x,'R10',t,y,k,z['ms']))
                    rows.extend(attach(batch,g,j,s,f))
        cost.append(dict(g=g,read_cache_ms=prep,three_arms_ms=duration(tic),n=len(req[g]),requests=sum(map(len,req[g].values()))))
    assert len(rows)==4381*3*4
    if job=='replay':
        ref=list(read('pred/learn.csv'));assert len(rows)==len(ref)
        checks=0
        for row0,r in zip(ref,rows):
            for k,v in row0.items():
                if k=='ms':continue
                assert v==str(r.get(k,'')),(k,v,r)
                checks+=1
        assert obj('pred/learn.json')['sha']==sha('pred/learn.csv')
        print('All deterministic columns reloaded',len(rows),checks)
        return dict(equal=len(rows),fields=checks)
    table('pred/learn.csv',rows,table_rows(rows));table('pred/learn_cost.csv',cost)
    out=dict(rows=len(rows),model=pins,source=code('plan.md config.json run.py learner.py core.py single.py residual.py'),
             sha=sha('pred/learn.csv'),time=now())
    dump('pred/learn.json',out)
    return out
