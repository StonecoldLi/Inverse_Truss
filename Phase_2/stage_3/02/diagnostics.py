"""Frozen old 0a-H weights. Development-only difference checks, no fitting or selection."""
from setup02 import *
sys.path[:0]=[str(OUT.parent/'00'),str(P/'stage_2/03')]
from metrics import metric,FLOOR,nodal,peak
import ops

def weights():
    base=P/'stage_2/03'
    trainlog=index(read(base/'training.csv'),'id')
    for seed,step in [(11,9900),(29,10000),(47,9600)]:
        r=trainlog[f'0aH_130_{seed}']
        w=base/'runs'/r['id']/'weights.npz'
        assert int(r['beststep'])==step and sha(w)==r['weights_sha']
        with np.load(w,allow_pickle=False) as z:
            W=[z[f'w{i}'][step//100-1] for i in range(5)]
        yield dict(seed=seed,step=step,weights_sha=r['weights_sha'],model='0aH_130'),W

def score(row,name,truth,pred):
    es=[]
    for q,a,b in zip('uNR',truth,pred):
        r=metric(q,a,b)
        assert r['valid']
        row.update({name+'_'+q+'_'+k:v for k,v in r.items()})
        es.append(r['e'])
    row[name+'_E']=np.mean(es)
def physical(row,x,F,pred):
    U,N,R,bal=nodal(x,pred[0],F.reshape(-1,3))
    row.update(pred_balance=bal,pred_axial=rel(pred[1],N,1e-6),pred_R=rel(pred[2],R,1.))
def sample():
    increments=[];coef=[];weights0=list(weights())
    for t in dev:
        root=Path('work')/t
        x=geometry(t);z=unpack(root/'forces.npz');y=unpack(root/'targets.npz')
        ix=list(z['keys']).index
        pr=index(read(OUT/root/'projection.csv'),'key','space')
        k=ops.state(x,'H');G=ops.graph(x,k)
        keys=['C01']+winds+[b for b,s in dv.items() if s['kind'] in ('W','coeff')]
        assert len(keys)==15 and len(set(keys))==15
        F=z['F'][list(map(ix,keys))]
        for ident,W in weights0:
            prediction=ops.predict(G,W,F,x,k)
            def result(key):return [v[keys.index(key)] for v in prediction]
            def truth(key):return [y[q][ix(key)] for q in 'uNR']
            for b in keys[5:]:
                spec=dv[b];w=spec['wind']
                row=dict(**meta(t),**ident,key=b,group=spec['group'],pure=w,derived_only=1)
                if spec['kind']=='W':
                    df=z['F'][ix(b)]-z['F'][ix(w)]
                    row.update(free_delta_N=norm(df[x['free']]),fixed_delta_N=norm(df[x['fixed']]))
                    for name in ('old8','mixed20','contact','planned'):
                        r=pr['delta_'+b,name]
                        for a in ('eta','eta_raw','dual_ge_030'):row[name+'_'+a]=r[a]
                    dy=[a-c for a,c in zip(truth(b),truth(w))]
                    dp=[a-c for a,c in zip(result(b),result(w))]
                    score(row,'delta',dy,dp);score(row,'total',truth(b),result(b))
                    physical(row,x,df,dp)
                    increments.append(row)
                else:
                    combo=[a+spec['coef']*c for a,c in zip(result('C01'),result(w))]
                    score(row,'self',result(b),combo)
                    score(row,'sumFE',truth(b),combo);score(row,'directFE',truth(b),result(b))
                    physical(row,x,z['F'][ix(b)],combo)
                    coef.append(row)
    assert len(increments)==540 and len(coef)==360
    table('wind_delta.csv',increments);table('coefficient_checks.csv',coef)
    summary=[]
    for kind,rows,names in [('wind',increments,['total','delta']),('coeff',coef,['self','sumFE','directFE'])]:
        for seed,group,name in product((11,29,47),sorted({r['group'] for r in rows}),names):
            sub=[r for r in rows if r['seed']==seed and r['group']==group]
            assert len(sub)==(60 if kind=='wind' else 120)
            for q in 'uNRE':
                res=dict(diagnostic=kind,group=group,seed=seed,measure=name,q=q,planned=len(sub),valid=len(sub),failures=0)
                key=name+'_'+q
                if q!='E':
                    for m in ['near','pass2','pass99','joint']:res[m]=sum(r[key+'_'+m] for r in sub)
                    for m in ['abs_error','RMSE']:res['mean_'+m]=np.mean([r[key+'_'+m] for r in sub])
                    key+='_e'
                vals=[r[key] for r in sub]
                res.update(mean=np.mean(vals),median=np.median(vals),P95=np.quantile(vals,.95),max=max(vals),
                     parent_P95=np.quantile([np.mean([r[key] for r in sub if r['tag']==t]) for t in dev],.95))
                summary.append(res)
    table('diagnostic_summary.csv',summary)
if __name__=='__main__':sample()

