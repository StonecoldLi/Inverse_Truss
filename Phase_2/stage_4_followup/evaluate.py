"""Development scoring and out-of-family diagnostics only. Runs on CPU FP64 after all three weights are frozen."""
from measures import *
def model_predictions(methods,out):
    def gen(t,x,Y):
        for name,seed,predict in methods:
            pred=predict(x,x['F'])
            d=out/'responses'/t;d.mkdir(parents=True,exist_ok=True)
            np.savez(d/f'{name}_{seed}.npz',**dict(zip('uNR',pred)))
            yield name,seed,pred
    run_score(out,gen)
def load_predictions(path,t,arm,s):return vals(load(path/'responses'/t/f'{arm}_{s}.npz'))
def baseline_pred(t,s):
    return vals(load(DEV/'predictions'/t/f'B11_{s}_20000.npz'))
def explain_changes(x0,x1,Y0,Y1,P0,P1):
    # Compare changes on common DOFs; full free/fixed embedding for added constraints.
    def fill(x,V):
        u,n,r=V;U=np.zeros_like(x['F']);R=U.copy();U[:,x['free']]=u;R[:,x['fixed']]=r
        return U,n,R
    gap=lambda A,B:[b-a for a,b in zip(fill(x0,A),fill(x1,B))]
    return numeric(gap(Y0,Y1),gap(P0,P1))
def condition(methods,out,original=False):
    data=[];comparisons=[]
    for r in read(COND/'variants.csv'):
        t=r['tag'];name=r['condition'];z=load(COND/r['path'],r['sha256'])
        Y=vals(z);keys=list(z['keys']);ph=list(z['phase']);x={k:z[k] for k in GEOM}
        ids={k:z[k] for k in ('node_ids','member_ids')}
        assert max(relative(a,b) for a,b in zip(exact(x),Y))<1e-8
        t0=next(h for h in devbook() if h['tag']==t);x0,ids0,k0,y0=devget(t0)
        assert np.array_equal(ids0['node_ids'].astype(int),ids['node_ids'].astype(int))
        assert np.array_equal(ids0['member_ids'].astype(int),ids['member_ids'].astype(int))
        idx=[k0.index(k) for k in keys]
        x0=dict(x0,F=x0['F'][idx]);Y0=[v[idx] for v in y0]
        extra=list(np.setdiff1d(x['fixed'],x0['fixed']))
        if name=='support':assert len(extra)==1 and extra[0]%3==2 and np.array_equal(x['F'],x0['F'])
        for arm,s,predict in methods:
            h=dict(meta(t),condition=name,arm=arm,seed=s)
            if original:
                P0=baseline_pred(t,s)
                z1=load(COND/'predictions'/Path(r['path']).name)
                P=[z1[f'{q}_{s}'] for q in 'uNR']
            else:
                P0=load_predictions(out,t,arm,s);P=predict(x,x['F'])
            P0=[v[idx] for v in P0]
            delta=explain_changes(x0,x,Y0,Y,P0,P);old=numeric(Y0,P0)
            rec=layer(x,ids,keys,Y,P,h)
            for j,d in enumerate(rec):
                d.update(phase=ph[j],original_E=old['E'][j],**{'delta_'+q:delta[q][j] for q in ['E','u','N','R']})
                if extra:
                    fpos=np.flatnonzero(x['fixed']==extra[0])[0];rv=Y[2][j,fpos]/1000;pv=P[2][j,fpos]/1000
                    d.update(node=ids['node_ids'][extra[0]//3],support_force=x['F'][j,extra[0]]/1000,
                             added_true_kN=rv,added_pred_kN=pv,added_AE_kN=abs(pv-rv))
                data.append(d)
    table(out/'condition.csv',data)
def topology(methods,out):
    path=S/'05/sample52';rows=[];fail=[]
    for r in read(path/'families.csv'):
        tag=r['case'];z=load(path/'arrays'/(tag+'.npz'))
        assert list(z['keys'][:5])==['V','A','B','H','D']
        x={k:z[k] for k in GEOM};ids={k:z[k] for k in ('node_ids','member_ids')}
        x['F']=x['F'][:5];Y=[v[:5] for v in vals(z)]
        assert max(relative(a,b) for a,b in zip(exact(x),Y))<1e-8
        for arm,s,predict in methods:
            h=dict(tag=tag,parent=r['parent'],family=r['family'],band=r['band'],side=r['side'],pattern=r['pattern'],bars=r['bars'],arm=arm,seed=s)
            try:
                P=predict(x,x['F'])
            except (ValueError,np.linalg.LinAlgError) as err:
                fail.append(dict(h,loads=5,error=str(err)));continue
            rows.extend(layer(x,ids,list(z['keys'][:5]),Y,P,h))
    table(out/'topology.csv',rows)
    table(out/'unsupported.csv',fail,keys=['tag','parent','family','band','side','pattern','bars','arm','seed','loads','error'])
def gnn_methods():
    from graphnet import getmodel,predict
    methods=[]
    for s in SEEDS:
        w=NET/f'net_{s}.pt';p=jread(NET/f'run_{s}.json');assert p['step']==20000 and p['sha']==sha(w) and p['net_sha']==sha(ROOT/'graphnet.py')
        net=getmodel(w)
        methods.append(('GNN',s,lambda x,F,net=net:predict(net,x,F)))
    return methods
def network_precision(methods):
    from graphnet import getmodel,predict,torch
    sys.path.insert(0,str(NET))
    from preflight import algebra
    errs=[];pr=[];tr=view('train')
    for arm,s,m in methods:
        dbl=getmodel(NET/f'net_{s}.pt');fl=getmodel(NET/f'net_{s}.pt',dtype=torch.float32)
        for t in ['train_C1_S3_10','train_C2_S2_01','train_F1_S1_01']:
            x=tr.inputs(t);r=algebra(dbl,x);assert max(r.values())<1e-10
            errs.append(dict(tag=t,seed=s,**r))
            a=predict(dbl,x); b=predict(fl,x)
            for q,v,w,flr in zip('uNR',a,b,FLOOR):
                v0=vrel(w,v,flr);pr.append(dict(tag=t,seed=s,q=q,maxrel=v0.max(),meanrel=v0.mean(),maxabs=np.max(abs(w-v))))
    table(NET/'algebra_frozen.csv',errs);table(NET/'precision.csv',pr)
    print('precision max',max(v['maxrel'] for v in pr),flush=True)
def run_net():
    methods=gnn_methods();network_precision(methods)
    model_predictions(methods,NET)
    condition(methods,NET);condition([('B11',s,None) for s in SEEDS],BASE,original=True)
    topology(methods,NET)
def run_basis():
    from physical import basis_methods
    methods=basis_methods()
    model_predictions(methods,BAS);condition(methods,BAS);topology(methods,BAS)
if __name__=='__main__':
    assert sys.argv[1] in ('net','basis')
    (run_net if sys.argv[1]=='net' else run_basis)()
