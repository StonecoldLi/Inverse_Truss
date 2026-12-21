"""07.1. Open training/development inputs and released run records only."""
from common07 import *
import model03 as b
import setup02 as old
import grid_check
def models():
    roster=read(S/'04/scale_split.csv')
    assert [r['S_tag'] for r in roster]==b.tr
    assert len({r[g+'_parent'] for r in roster for g in 'SM'})==182
    W=[];history=[]
    for s in seeds:
        orders=load(S/f'03/orders/{s}.npz')
        for a in arms:
            src='B11' if a=='recovered' else a
            if src in b.A or src=='M':
                folder='03' if src in b.A else '04'
            else:folder='06/'+{'hard':'hard_B','energy':'energy_062','balance':'balance_062'}[src]
            f=S/folder/f'runs/{src}_{s}.npz'
            r,=[z for z in read(S/folder/'runs.csv') if int(z['seed'])==s and (a in ('hard','energy','balance') or z['arm']==src)]
            assert sha(f)==r['weights_sha'] and int(r['steps'])==20000
            stream='H_index' if src in ('B00','B10') else 'Hplus_index'
            for m in modes:
                step=20000 if m=='fixed' else int(r['best'])
                wids=list(range(5 if src in ('B00','B01') else 9)) if src in b.A or src=='M' else [0,1,2,5,6]
                indices=orders[stream][:step]
                assert np.array_equal(indices//50,orders['parent'][:step])
                assert len(np.unique(indices))==130*(38 if stream=='H_index' else 50)
                W.append(dict(arm=a,seed=s,mode=m,step=step,source=f.relative_to(S).as_posix(),sha=sha(f),
                  indices=' '.join(map(str,wids)),derived=int(a=='recovered'),truncated=r['budget_truncated'],
                  stream=stream,distribution='M' if a=='M' else 'S',id=f'{a}_{s}_{step}',weight=f'{src}_{s}_{step}'))
                for j,t in enumerate(roster):
                    if t['X_parent']!='1':continue
                    assert t['S_tag']==t['M_tag'] and t['shared']=='1'
                    n=int(np.sum(indices//50==j));assert n>0
                    history.append(dict(arm=a,seed=s,mode=m,step=step,tag=t['S_tag'],parent=t['S_parent'],draws=n,
                                      train_X=0,source=stream))
    assert len(history)==54*9
    table(R/'models.csv',W);table(R/'training_exposure.csv',history)
    print('model aliases, unique outputs, distinct fitted states',len(W),len(set(w['id'] for w in W)),len(set(w['weight'] for w in W)))
def dev():
    rs=[]
    for t in b.dv:
        x=b.dev.inputs(t);ids=b.dev.ids(t);j=old.records[t]
        meta=dict(role='main',grid_class='development',**{k:j[k] for k in ('parent','family','scale','m','n','bars')})
        rs.append(register('dev',t,x,ids,b.dev.keys(t),meta))
    table(R/'dev/inputs.csv',rs)
    check=grid_check.check()
    assert check==[{k:(int(v) if v.isnumeric() else v) for k,v in a.items()} for a in read(S/'04/grid_reserve.csv')]
    assert [a['also_excluding_pilot'] for a in check[::3]]==[2,6,19,19,30]
    table(R/'dev/grid_count.csv',check)
    dest=R/'dev/inputs';z=load(dest/(b.dv[0]+'.npz'))
    for key in ['targets','parent','arm','key']:
        p=R/'dev/inputs'/('denial_'+key+'.npz')
        pack(p,**z,**{key:np.zeros(1)})
        try:inputs(R/'dev',dict(tag=p.stem,sha=sha(p),nkeys=54))
        except PermissionError:continue
        raise AssertionError('unauthorized')
if __name__=='__main__':models();dev()
