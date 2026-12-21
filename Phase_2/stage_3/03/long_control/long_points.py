"""Paired 01.2 point diagnostics. Compare retrained B11L with B11 and toggle only the new path."""
from long_score import weights
from long_model import *
arms=('B11','B11L','B11L_off')
def models():
    w={(v['seed'],'B11L'):a for v,a in weights() if v['mode']=='fixed'}
    for s in seeds:
        r=read(f'runs/B11_{s}.json');path=f'runs/B11_{s}.npz'
        assert sha(path)==r['weights_sha'] and r['fixed']==20000
        z=load(path)
        w[s,'B11']=[z['w'+str(i)][199].copy() for i in range(9)]
    return w
def inputs(t):
    rs=[r for r in rows(S/'01/point_keys.csv') if r['tag']==t]
    assert len(rs)==24
    f=S/'01'/rs[0]['file'];assert {r['sha256'] for r in rs}=={sha(f)}
    x=dev.inputs(t,['C01']);ids=dev.ids(t);d=load(f)
    assert np.array_equal(d['member_id'],ids['member_ids']) and np.array_equal(d['free_dof'],x['free'])
    F=np.zeros((24,x['xyz_m'].size));F[:,x['free']]=d['Ffree_N']
    for j,r in enumerate(rs):
        v=int(r['node0'])
        assert r['load']==d['load'][j] and r['parent']==str(d['parent'])
        assert r['node_id']==ids['node_ids'][v]==d['node_id'][j]
        assert np.count_nonzero(F[j])==1 and F[j,3*v+2]==-1000
    return x,F,[d[k] for k in ['u_m','N_N','R_N']],rs

def bench(t,x,G,F,W):
    p=P/'timing'/(t+'.json')
    if (R/p).exists():return read(p)
    times=defaultdict(list)
    for k in range(5):
        for arm in (arms[:2] if k%2==0 else arms[:2][::-1]):
            func=prediction if arm=='B11' else predict_long
            tic=now();v=func(x,G,F,W[11,arm]);dt=now()-tic
            assert all(np.isfinite(a).all() for a in v)
            if k:times[arm].append(dt)
    r=dict(tag=t,seed=11,batch=24,bars=len(x['connectivity']),device='CPU FP64',warm=1,repeats=4,
        **{a+'_s':float(np.median(b)) for a,b in times.items()},**{a+'_raw':b for a,b in times.items()})
    dump(p,r);return r

def run():
    W=models();timing=[];logs=[];bygraph=[];pair=[];audit=[];failed=[];legacy_gap=[]
    old={(r['tag'],int(r['seed']),r['key'],r['q'],r['bin']):r for r in rows('distance_bins.csv') if r['arm']=='B11'}
    assert len(old)==5832
    for t in read(S/'02/plan.json')['cross']:
        x,F,Y,rs=inputs(t);G=graph(x)
        timing.append(bench(t,x,G,F,W))
        spdist=distance(x,np.unique(x['fixed']//3))
        D=[reach(x,f) for f in F]
        L=combined(x,F);local=[v[:,:,:K] for v in L]
        for s in seeds:
            on=W[s,'B11L']
            outputs=[prediction(x,G,F,W[s,'B11'],features0=local),predict_long(x,G,F,on,L),
                     prediction(x,G,F,without(on),features0=local)]
            valid=np.array([np.logical_and.reduce([np.isfinite(v).all(1) for v in w]) for w in outputs])
            common=valid.all(0)
            for a,h in np.argwhere(~valid):
                failed.append(dict(tag=t,seed=s,arm=arms[a],key=rs[h]['load'],new_vs_B11=int(valid[0,h])))
            for j,(q,y,floor) in enumerate(zip(Q,Y,o.FLOOR)):
                points=defaultdict(list);bybin=defaultdict(list)
                for h,r in enumerate(rs):
                    if not common[h]:continue
                    dst=D[h][j];truth=norm(y[h]);den=max(truth,floor)
                    vals=np.array([a[j][h] for a in outputs])
                    err=vals-y[h];total=norm(err,axis=1)**2/den**2
                    contrib=[]
                    masks=[dst<=4,(dst>=5)&(dst<=8),dst>=9]
                    for bin_id,mask in zip(('0-4','5-8','9+'),masks):
                        n=int(mask.sum());v=norm(err[:,mask],axis=1)**2/den**2
                        localtruth=norm(y[h,mask])
                        contrib.append(v)
                        archived=old.pop((t,s,r['load'],q,bin_id))
                        assert archived['node']==r['node_id'] and int(archived['count'])==n and int(archived['step'])==20000
                        assert int(float(archived['support_hop']))==spdist[int(r['node0'])]
                        if n:
                            rmse=norm(err[:,mask],axis=1)/np.sqrt(n)
                            bybin[bin_id].append(np.stack([v,rmse,total]))
                            legacy_gap.append(abs(float(archived['contribution'])-v[0]))
                            assert np.isclose(float(archived['RMSE']),rmse[0],rtol=1e-10,atol=1e-12)
                        else:assert archived['contribution']==archived['RMSE']==''
                        for a,arm in enumerate(arms):
                            logs.append(dict(**meta(t),seed=s,arm=arm,step=20000,key=r['load'],node=r['node_id'],
                                support_hop=spdist[int(r['node0'])],q=q,bin=bin_id,count=n,valid=int(n>0),
                                truth_norm=truth,near_zero=int(truth<=floor),bin_truth_norm=localtruth if n else '',
                                bin_near_zero=int(localtruth<=floor) if n else '',RMSE=rmse[a] if n else '',
                                contribution=v[a] if n else '',total=total[a]))
                    near=contrib[0];far=contrib[1]+contrib[2]
                    discrepancy=abs(near+far-total).max()
                    assert discrepancy<1e-10*max(1.,max(total))
                    audit.append(dict(tag=t,seed=s,key=r['load'],q=q,max_sum_gap=discrepancy,
                        far_components=int((dst>4).sum()),off_delta_far=norm((vals[1]-vals[2])[dst>4])/den if (dst>4).any() else ''))
                    if (dst>4).any():
                        v=np.stack([near,far,total])
                        points['any_far'].append(v)
                        if (dst<=4).any():points['both'].append(v)
                for bin_id in ('0-4','5-8','9+'):
                    group=bybin[bin_id]
                    if group:b=np.mean(group,axis=0)
                    for a,arm in enumerate(arms):
                        bygraph.append(dict(**meta(t),seed=s,arm=arm,q=q,bin=bin_id,planned=24,valid=len(group),
                            contribution=b[0,a] if group else '',RMSE=b[1,a] if group else '',total=b[2,a] if group else ''))
                for scope,arr in points.items():
                    v=np.mean(arr,axis=0)
                    pair.append(dict(**meta(t),seed=s,q=q,scope=scope,planned=24,paired=len(arr),
                        **{arm+'_'+field:v[k,a] for a,arm in enumerate(arms) for k,field in enumerate(('near','far','total'))
                           if scope=='both' or field!='near'}))
        print(t,flush=True)
    if failed:
        table(P/'point_failures.csv',failed)
        raise ValueError('incomplete point comparison')
    assert len(logs)==17496 and not old and max(legacy_gap)<1e-10
    table(P/'inference_time.csv',timing);table(P/'distance_bins.csv',logs);table(P/'distance_by_parent.csv',bygraph)
    table(P/'point_check.csv',audit);table(P/'near_far.csv',pair)
    summary=[]
    for scope,q,s in product(('both','any_far'),Q,[*seeds,'mean']):
        part=[r for r in pair if r['scope']==scope and r['q']==q and s in ('mean',r['seed'])]
        factor=3 if s=='mean' else 1
        assert len(part)==9*factor
        out=dict(scope=scope,q=q,seed=s,graphs=9,planned_per_seed=216,common_per_seed=sum(r['paired'] for r in part)//factor)
        # The all-far sensitivity includes R cases with no near support. Do not pool
        # nonexistent near bins as zeros in this secondary view.
        parts=('near','far','total') if scope=='both' else ('far','total')
        for a,k in product(arms,parts):
            out[a+'_'+k]=np.mean([r[a+'_'+k] for r in part])
        for k in parts:
            b=out['B11_'+k];l=out['B11L_'+k];off=out['B11L_off_'+k]
            out[k+'_gain']=1-l/b if b>1e-12 else ''
            out[k+'_gain_vs_off']=1-l/off if off>1e-12 else ''
        if scope=='both' and s!='mean':
            prev=next(r for r in rows('condition_B.csv') if r['q']==q and int(r['seed'])==s)
            assert int(prev['paired'])==out['common_per_seed']
            for k in ('near','far'):assert abs(out['B11_'+k]-float(prev['B11_'+k]))<1e-10
        summary.append(out)
    table(P/'distance_summary.csv',summary)
    dump(P/'distance_status.json',dict(points=216,planned=648,paired=648,failures=failed,rows=len(logs),
        blank_bins=sum(1-r['valid'] for r in logs),max_legacy_gap=max(legacy_gap),max_bin_gap=max(r['max_sum_gap'] for r in audit)))
if __name__=='__main__':run()

