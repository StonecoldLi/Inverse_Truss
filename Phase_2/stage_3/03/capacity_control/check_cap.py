"""Read-only B01W audit. Optional 'record' writes a new audit receipt and per-parent differences."""
from cap_plan import *
from score_cap import weights,modes
def check_cap(record=False):
    audit_prior()
    plan=read(P/'plan.json')
    assert plan['previous']==prior_sha and plan['original_D']==sha('D.json')
    for k,h in plan['locked'].items():assert sha(P/k)==h,k
    for k,h in plan['evidence'].items():assert sha(k)==h,k
    count=lambda path:len(rows(P/path))
    assert count('runs.csv')==3 and count('learning.csv')==600 and count('time.csv')==9
    assert count('batch_pairs.csv')==19500 and count('coverage.csv')==756
    assert count('envelopes.csv')==540 and count('bound_check.csv')==count('coefficient.csv')==1080
    assert count('selection_checks.csv')==72 and count('paired_effects.csv')==2880
    assert all(r['common']==r['planned']==r['all_arms'] and r['new_fail']=='0' for r in rows(P/'coverage.csv'))
    assert min(float(r['margin']) for r in rows(P/'bound_check.csv'))>=-1e-9
    assert max(float(r['self_E']) for r in rows(P/'coefficient.csv'))<1e-10
    assert read(P/'pair_status.json')['fixed_common']==4500
    pairs=rows(P/'batch_pairs.csv');validation=assemble(sel)
    val_gap=[];n=0
    for s in seeds:
        run=read(P/f'runs/B01W_{s}.json');stem=P/f'runs/B01W_{s}.npz'
        assert sha(stem)==run['weights_sha'] and run['plan_sha']==sha(P/'plan.json')
        idx=load(f'orders/{s}.npz')['Hplus_index']
        assert idx.shape==(20000,16) and sha(f'orders/{s}.npz')==run['order_sha']
        ctr=np.bincount(idx.ravel())
        for a in ('B01','B11'):
            v=read(f'runs/{a}_{s}.json')
            assert run['order_sha']==v['order_sha'] and run['init_shared']==v['init_global']
        for r in [r for r in pairs if int(r['seed'])==s]:
            i=int(r['index'])
            assert tr[i//50]==r['tag'] and keys[i%50]==r['key'] and r['state']=='H'
            assert ctr[i]==int(r['B01'])==int(r['B01W'])==int(r['B11'])
            n+=int(r['B01W'])
        state=load(stem)
        assert int(state['step'])==20000 and len(state)==16
        assert all(np.isfinite(a).all() for a in state.values())
        W=[state['w'+str(i)] for i in range(5)]
        assert [v.shape[1:] for v in W]==[(42,53),(19,53),(53,54),(53,80),(53,36)]
        assert sum(v[0].size for v in W)==plan['params']==12243
        assert abs(12243-12352)<abs(231*54-12352)
        assert all(np.any(np.diff(v,axis=0)!=0,axis=(1,2)).all() for v in W)
        log=rows(P/f'runs/B01W_{s}.csv')
        for j,r in enumerate(log):
            assert int(r['step'])==100*(j+1) and int(r['valid'])==612
            scores=validate([a[j] for a in W],validation)
            val_gap.extend(abs(scores[k]-float(r[k])) for k in ('template','primary','selection'))
        assert run['best']==int(min(log,key=lambda x:float(x['selection']))['step'])
        assert run['template_best']==int(min(log,key=lambda x:float(x['template']))['step'])
    assert n==960000 and len(val_gap)==1800 and max(val_gap)<1e-10
    # Independent global forward: pool and gate without calling prediction/encode.
    models=weights();gaps=[];values={}
    for t in dv:
        x=dev.inputs(t);Y=dev.targets(t);G=graph(x)
        data=rows(P/'scores'/(t+'.csv'))
        assert len(data)==486 and all(v['valid']=='1' for v in data)
        by_key={(int(r['seed']),r['mode'],r['key']):r for r in data}
        assert len(by_key)==486
        f=x['F'].copy();f[:,x['fixed']]=0.
        z=np.einsum('ij,bik->bjk',G['pool'],f.reshape(len(f),-1,3)).reshape(len(f),42)
        for info,w in models:
            h=(z@w[0])*(1+np.tanh(G['g']@w[1]))
            for j,(q,b,d) in enumerate(zip(Q,'UNT',o.FLOOR)):
                predicted=h@(w[j+2]@G[b].T)
                if q=='R':predicted-=x['F'][:,x['fixed']]
                e=norm(predicted-Y[q],axis=1)/np.maximum(norm(Y[q],axis=1),d)
                for i,k in enumerate(evalkeys):
                    a=by_key[info['seed'],info['mode'],k]
                    assert int(a['step'])==info['step'] and a['tag']==t
                    gaps.append(abs(e[i]-float(a[q])))
        if t in sel:
            for a in data+rows('scores/'+t+'.csv'):
                if a['mode']=='fixed' and a['arm'] in ['B00','B01','B01W','B11'] and a['key'] in templates+inner:
                    key=(a['arm'],t,int(a['seed']),a['key'])
                    assert a['valid']=='1' and int(a['step'])==20000 and key not in values
                    values[key]=[sum(float(a[q]) for q in Q)/3,float(a['N'])]
    assert len(gaps)==43740 and max(gaps)<1e-10 and len(values)==7344
    def aggregate(arm,keys0):
        return np.array([[[values[arm,t,s,k] for k in keys0] for t in sel] for s in seeds]).mean(axis=2)
    parent=[]
    for r in rows(P/'D.csv'):
        a,b=r['ref'],r['arm']
        x=aggregate(a,inner)[:,:,0];y=aggregate(b,inner)[:,:,0]
        gain=1-y.mean(1)/x.mean(1)
        change=aggregate(b,templates).mean((0,1))/aggregate(a,templates).mean((0,1))-1
        p95=np.quantile(y,.95,axis=1).mean()/np.quantile(x,.95,axis=1).mean()-1
        ok=np.median(gain)>=.05 and (gain>0).sum()>=2 and max(*change,p95)<=.05
        assert int(r['D'])==int(ok) and int(r['new_fail'])==0 and int(r['paired'])==1836
        assert abs(float(r['delta_pp'])-100*(x-y).mean())<1e-10
        for col,v in zip(['median_gain','template_degradation','template_N_degradation','parent_P95_degradation'],
                         [np.median(gain),*change,p95]):assert abs(float(r[col])-v)<1e-12
        if (a,b)==('B01W','B11'):
            for j,t in enumerate(sel):
                parent.append(dict(**meta(t),B01W=x[:,j].mean(),B11=y[:,j].mean(),
                    delta_pp=(x-y)[:,j].mean()*100,positive_seeds=int((x[:,j]>y[:,j]).sum())))
    assert len(parent)==18
    report=dict(draws=n,observations=14580,raw_channels=len(gaps),max_channel_gap=max(gaps),
        rechecked_checkpoints=600,max_selection_gap=max(val_gap),D_records=len(values),
        original_D=sha('D.json'),prior_files=595)
    if record:
        table(P/'main_parents.csv',parent)
        dump(P/'audit.json',report)
    else:
        assert read(P/'audit.json')==report
        assert all({k:str(v) for k,v in r.items()}==s for r,s in zip(parent,rows(P/'main_parents.csv'),strict=True))
    print(report)
if __name__=='__main__':check_cap(sys.argv[1:]==['record'])
