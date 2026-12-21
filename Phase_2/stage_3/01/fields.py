"""01.1 reference joins and common field evaluation. Vectors are rows by load."""
from shared import *
import re
ROOT=PHASE/'Phase2_stage_3_idea.md'
lib=o.Library('dev')
codes=('u','N','R')
cuts=(1e-12,1e-10,1e-14)
old_idx=o.read('index.json')
assert old_idx['total'][:38]==o.H
old_scores=index([r for r in rows(file03('parents.csv')) if r['stage']=='best' and
                  r['method'] in ('0aH_130','0bH_130') and r['output']=='model'],
                 lambda r:(r['tag'],r['method'][:2],int(r['seed'])))
assert set(old_scores)==set(product(dev,['0a','0b'],seeds))
def weights(arm,s):
    step=int(log[f'{arm}H_130_{s}']['beststep'])
    return step,[w[step//100-1] for w in saved(arm,s)]
W={(a,s):weights(a,s) for a,s in product(['0a','0b'],seeds)}
def data(t):
    assert t in dev and lib.items[t]['parent']==roster[t]['parent']
    x=lib.inputs(t)
    y=lib.targets(t)
    k=o.state(x,'H')
    G=o.graph(x,k)
    F=o.loads(x,o.H)
    Y=o.target(y,o.H)
    close(o.combos()@F[:8],F[8:],1e-8)
    assert all(np.isfinite(v).all() for v in [F,*Y])
    assert len(x['member_ids'])==int(roster[t]['bars'])
    return x,k,G,F,Y

def old_errors(t,a):
    result=[]
    with np.load(file03('cases/'+t+'.npz')) as f:
        for s in seeds:
            r=old_scores[t,a,s]
            i=int(r['pos'])
            assert old_idx['methods'][i]==dict(id=f'{a}H_130_{s}',step=W[a,s][0],output='model')
            assert int(r['step'])==W[a,s][0]
            values=np.stack([f['total_'+q][i,:38] for q in 'uNRE'],1)
            close(values[8:].mean(0),[float(r[q]) for q in 'uNRE'])
            result.append(values)
    return np.stack(result)

def bases(G):
    return [G[q] for q in 'UNT']
def offset(F,x,j):
    return F[:,x['fixed']] if j==2 else 0.
def denominators(Y):
    return [np.maximum(norm(y,axis=1),d) for y,d in zip(Y,o.FLOOR)]
def external():
    paths=[Path(p) for p in re.findall(r'\]\(([^)]*p2_projection(?:_900\.csv|\.py))\)',ROOT.read_text(encoding='utf8'))]
    assert len(paths)==2
    ext=[p for p in paths if p.suffix=='.csv'][0]
    audit=[]
    try:
        z=index(rows(ext),lambda r:(r['parent'],r['combo']))
        assert set(z)==set(product(dev,o.C))
        for t in dev:
            actual=old_errors(t,'0a').mean(0)
            for i,c in enumerate(o.C):
                r=z[t,c]
                assert all(r[q]==roster[t][q] for q in ('family','scale','bars'))
                close([float(r['actual_H_'+q+'_pct'])/100 for q in 'uNRE'],actual[i+8])
                e=[float(r['projection_'+q+'_pct'])/100 for q in 'uNRE']
                assert min(e)>=0 and np.isfinite(e).all()
                close(np.mean(e[:3]),e[3])
        for t in ['dev_F1_S1_01','dev_C2_S5_01']:
            x,k,G,F,Y=data(t)
            for c in ['C06','C07']:
                i=o.C.index(c)+8
                for j,q in enumerate(codes):
                    X=bases(G)[j]
                    f=offset(F[i:i+1],x,j)
                    b=(Y[j][i]+f).ravel()
                    coeff=np.linalg.lstsq(X,b,rcond=1e-12)[0]
                    e=norm(X@coeff-b)/max(norm(Y[j][i]),o.FLOOR[j])
                    ref=float(z[t,c]['projection_'+q+'_pct'])/100
                    audit.append(dict(tag=t,combo=c,channel=q,external=ref,independent=e,
                                      diff=abs(e-ref),truth_norm=norm(Y[j][i]),Fc_norm=norm(f)))
                    close(e,ref)
        print('900 external keys verified. Max sample difference',max(v['diff'] for v in audit))
        table('spot_checks.csv',audit)
        table('references.csv',[dict(path=str(p),sha256=sha(p)) for p in paths if p.exists()])
        return z
    except (OSError,AssertionError,KeyError,ValueError) as exc:
        print('rebuild required',repr(exc))
        write('external_failure.txt',repr(exc).encode('utf8'))
        return {}

def verify_truth(x,k,F,Y):
    rec,res=o.recover(x,k,F,Y[0])
    e=norm(res,axis=1)/np.maximum(1e-12,norm(F[:,x['free']],axis=1))
    assert max(e)<1e-8
    for v,y,d in zip(rec,Y,denominators(Y)):assert max(norm(v-y,axis=1)/d)<1e-8
    return e

def measure(x,k,F,Y,V):
    rec,res=o.recover(x,k,F,V[0])
    err=np.stack([o.rel(p,t,j) for j,(p,t) in enumerate(zip(V,Y))],1)
    assert np.isfinite(err).all()
    m=dict(equil=norm(res,axis=1)/np.maximum(norm(F[:,x['free']],axis=1),1e-12),
           constitutive=o.rel(V[1],rec[1],1),reaction=o.rel(V[2],rec[2],2))
    for j,(q,t,p) in enumerate(zip(codes,Y,V)):
        absolute=norm(p-t,axis=1)
        d=norm(t,axis=1)
        cen=norm(t-t.mean(axis=1,keepdims=True),axis=1)
        r2=1-np.divide(absolute**2,cen**2,out=np.full_like(cen,np.nan),where=cen>0)
        m[q]=err[:,j]
        m['abs_'+q]=absolute
        m['near_'+q]=(d<=o.FLOOR[j]).astype(int)
        m['rmse_'+q]=absolute/np.sqrt(t.shape[1])
        m['r2_'+q]=[v if np.isfinite(v) else None for v in r2]
        m['hit2_'+q]=((err[:,j]<=.02)&(d>o.FLOOR[j])).astype(int)
        m['hit99_'+q]=(r2>=.99).astype(int)
        m['joint_'+q]=m['hit2_'+q]*m['hit99_'+q]
    m['E']=err.mean(1)
    m['MS']=(err**2).mean(1)
    return m,err

def physical(x,Y,V,context,loads,env):
    v={}
    for label,(u,n,_) in [('',V),('FE_',Y)]:
        idx=x['free']%3==2
        cols=np.argmax(abs(u[:,idx]),axis=1)
        v[label+'uz_m']=u[:,idx][np.arange(len(u)),cols]
        v[label+'node']=x['node_ids'][x['free'][idx][cols]//3]
        for sign,name in [(1,'tension'),(-1,'compression')]:
            a=np.argmax(sign*n,axis=1)
            v[label+name+'_N']=n[np.arange(len(n)),a]
            v[label+name+'_id']=x['member_ids'][a]
    idx=np.argsort(-abs(Y[1]),axis=1,kind='stable')[:,:int(np.ceil(.05*Y[1].shape[1]))]
    v['critical_ids']=['|'.join(line) for line in x['member_ids'][idx]]
    v['critical_delta_N']=['|'.join(map(str,line)) for line in np.take_along_axis(V[1]-Y[1],idx,axis=1).tolist()]
    if len(loads)==30:
        details={}
        for sign,label in [(1,'tension'),(-1,'compression')]:
            a=sign*Y[1];p=sign*V[1]
            peak=a.max(0);win=p.argmax(0)
            ties=a>=peak-np.maximum(1e-6,1e-8*abs(peak))
            good=ties[win,np.arange(len(win))]&(p.max(0)>0)
            valid=peak>0
            details[label+'_eligible']=int(valid.sum())
            details[label+'_hits']=int(good[valid].sum())
            details[label+'_mae_N']=np.mean(abs(peak-p.max(0))[valid]) if valid.any() else None
            details[label+'_ties']=int(((ties.sum(0)>1)&valid).sum())
        env.append(dict(**context,**details))
    return v

