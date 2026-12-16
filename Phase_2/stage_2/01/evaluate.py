"""Evaluate locked checkpoints on development data. B/R cannot influence the selection file."""
from predict import *
from load_paths import fixed_matrix
from probe import sync
from collections import defaultdict

def recover(g,u,F):
    free=~g["supports"].ravel()
    U=np.zeros((len(u),len(free)))
    U[:,free]=u
    U=U.reshape(len(u),-1,3)
    pos=g['xyz_m']
    i,j=g['connectivity'].T
    ax=pos[j]-pos[i]
    L=np.linalg.norm(ax,axis=1)
    unit=ax/L[:,None]
    N=np.sum((U[:,j]-U[:,i])*unit[None],axis=-1)*(g['E_Pa']*g['area_m2']/L)
    residual=-F.copy()
    for k in range(len(U)):
        np.add.at(residual[k],i,-N[k,:,None]*unit)
        np.add.at(residual[k],j,N[k,:,None]*unit)
    return N,residual.reshape(len(u),-1)[:,~free]

def response(data,t,out):
    return [out[t+'_'+q].astype(float) for q in Q]

def healthy_rows(meta,data,out,method):
    for tag,g in data.items():
        pred=response(data,tag,out)
        refs=[g[q][8:32] for q in Q]
        if method=='recovered':
            pred[1:]=recover(g,pred[0],g['F'][8:32])
            nt,rt=recover(g,refs[0],g['F'][8:32])
            for a,b in zip((nt,rt),refs[1:]):
                need(max(rel(x,y) for x,y in zip(a,b))<1e-10,'true_recovery:'+tag)
        for i in range(24):
            row=dict(**meta,method=method,tag=tag,parent=g['parent'],family=g['family'],scale=g['scale'],
                     bars=g['bars'],span=g['span'],case=f'C{i+1:02d}')
            for q,p,y in zip(Q,pred,refs):
                a=relative(p[i],y[i],q)
                row[q]=a['rel']
                row[q+'_abs']=np.linalg.norm(p[i]-y[i])
                row[q+'_max']=a['max_abs']
                row[q+'_ref']=a['ref_norm']
                row[q+'_worst_index']=a['worst_index']
            row['total']=np.mean([row[q] for q in Q])
            yield row

def aggregate(records,subset='all'):
    # Complete 24 combinations per parent. Tail over parent-load observations.
    by=defaultdict(list)
    for r in records:
        by[r['tag']].append(r)
    need(all(len(group)==len(set(x['case'] for x in group))==24 for group in by.values()),'load_count')
    row={k:records[0][k] for k in ('arm','role','epoch','snapshot','method')}
    row.update(subset=subset,parents=len(by),observations=len(records))
    for k in (*Q,'total'):
        a=[r[k] for r in records]
        row[k]=np.mean([np.mean([x[k] for x in v]) for v in by.values()])
        row[k+'_p95']=np.percentile(a,95)
    worst=max(records,key=lambda x:x['total'])
    row.update(worst=worst['total'],worst_tag=worst['tag'],worst_case=worst['case'])
    return row

def delta_rows(meta,data,out):
    for tag,g in data.items():
        for j in range(1,4):
            row=dict(**meta,tag=g['tags'][j],family=g['family'],member=g['ids'][j-1],scale=g['scale'])
            for c,q in enumerate(Q):
                y=g[q][32:]
                z=out[tag+'_'+q].astype(float)
                for k,name in ((0,'h'),(j,'m')):
                    row[name+'_'+q]=relative(z[k],y[k],q)['rel']
                tau=max(CFG['signal'][c],.001*np.linalg.norm(y[0]))
                delta=np.linalg.norm(y[j]-y[0])
                err=np.linalg.norm((z[j]-z[0])-(y[j]-y[0]))
                row.update({q+'_delta':delta,q+'_tau':tau,q+'_err':err,q+'_strong':delta>tau,
                    q+'_win':err<delta and delta>tau,q+'_rel':err/delta if delta>tau else 'not_evaluable'})
            yield row

def forward(net,z,mode,path):
    pred={}
    need(path=='direct' or (mode=='health' and path=='basis'),'evaluation_path')
    keys=group(z,mode,path)
    for t,v in z.items():
        if path=='basis':
            C=fixed_matrix(t,CFG['basis'],v['F'][:8],v['C'])
        batchkeys=[e for e in keys if e[0]==t]
        inp=inputs(z,batchkeys)
        for q,col in zip(Q,net(inp)):
            y=col.reshape(len(batchkeys),-1)
            if path=='basis':
                y=C@y
            pred[t+'_'+q]=y.cpu().numpy()
    return pred,keys

def benchmark(net,z,selected):
    for t,v in z.items():
        C=fixed_matrix(t,CFG['basis'],v['F'][:8],v['C'])
        groups={path:inputs({t:v},group({t:v},'health',path)) for path in ['basis','direct']}
        def once(path):
            output=net(groups[path])
            return [C@col.reshape(8,-1) for col in output] if path=='basis' else output
        for path in groups:
            for _ in range(5): once(path)
        timings={'basis':[],'direct':[]}
        for j in range(20):
            for path in (['direct','basis'] if j%2 else ['basis','direct']):
                start=sync()
                once(path)
                timings[path].append((sync()-start)*1000)
        for path,ts in timings.items():
            yield dict(arm=selected,tag=t,path=path,cases=24,repeats=20,median_ms=np.median(ts),
                       mean_ms=np.mean(ts),p95_ms=np.percentile(ts,95))

def load_prediction(folder,role,meta,data):
    path=folder/(role+'.npz')
    index=meta if role=='V' else read(folder/(role+'.json'))
    need(sha(path)==index['pred_sha'] and index['weight_sha']==meta['weight_sha'],'pred_sha')
    keys=group(data,meta['mode'])
    need(index['rows']==provenance(data,keys,meta['epoch'],meta['step']),'pred_key')
    return archive(path),index['rows']

@torch.no_grad()
def main():
    locked=read('selection.json')
    init=sha(ROOT/'selection.json')
    deterministic(CFG['seed'])
    healthy,detail,damage,individual,times,weights=[],[],[],[],[],[]
    for role in 'TVBR':
        data=load(role)
        z=tensors({t:{k:v for k,v in g.items() if k not in Q} for t,g in data.items()})
        for tag,item in z.items():
            g=data[tag]
            C=fixed_matrix(tag,CFG['basis'],g['F'][:8],g['C'])
            item['C']=torch.as_tensor(C,device=DVC,dtype=torch.float32)
        if role=='V':
            winner=locked['healthy']
            net,_=restore(winner,locked['locked'][winner])
            times.extend(benchmark(net,z,winner))
        for arm in locked['arms']:
            run=read(RUNS/arm/'result.json')
            best=locked['locked'][arm]
            for ep in sorted({2,best,run['epochs']}):
                net,m=restore(arm,ep)
                mode=run['mode']
                folder=RUNS/arm/f'e{ep:03d}'
                which='+'.join(k for k,v in [('second',2),('best',best),('last',run['epochs'])] if ep==v)
                header=dict(arm=arm,epoch=ep,snapshot=which,role=role)
                if role!='V':
                    pred,keys=forward(net,z,mode,'direct')
                    names=provenance(data,keys,ep,m['step'])
                    np.savez(folder/(role+'.npz'),**pred)
                    save(folder/(role+'.json'),dict(rows=names,weight_sha=m['weight_sha'],
                         pred_sha=sha(folder/(role+'.npz'))))
                pred,names=load_prediction(folder,role,m,data)
                weights.append(dict(**header,weight_sha=m['weight_sha'],states=len(names),params=run['params']))
                if mode=='damage':
                    res=pair_score(data,pred,names,ep,m['step'])
                    if role=='V': need(res['total_rel_L2']==m['score'],'pair_replay')
                    damage.append(header|dict(bypass=m['flags']['bypass'],stiffness=m['flags']['stiffness'])|
                            {k:v for k,v in res.items() if k!='parent_total_rel_L2'})
                    individual.extend(delta_rows(header,data,pred))
                    continue
                if role=='V': need(health_score(data,pred)==m['score'],'healthy_replay')
                methods=['direct']
                if ep==best:
                    methods+=['basis']
                    if arm in (locked['local'],'range'): methods+=['recovered']
                for method in methods:
                    if method=='basis':
                        out,_=forward(net,z,mode,'basis')
                        np.savez(folder/(role+'_basis.npz'),**out)
                    else: out=pred
                    rows=list(healthy_rows(header,data,out,method))
                    detail.extend(rows)
                    healthy.append(aggregate(rows))
                    for key in ('family','scale'):
                        for value in sorted({r[key] for r in rows}):
                            healthy.append(aggregate([r for r in rows if r[key]==value],value))
                    large=[r for r in rows if r['span']>=CFG['large_span_m']]
                    if large: healthy.append(aggregate(large,'span_ge_40m'))
        print('scored',role,len(detail),len(individual),flush=True)
    need(sha(ROOT/'selection.json')==init,'selection_changed')
    table('snapshot_index.csv',weights)
    table('healthy_cases.csv',detail)
    table('healthy_factorial.csv',healthy)
    table('range_ablation.csv',[r|dict(params=read(RUNS/r['arm']/'result.json')['params'])
         for r in healthy if r['arm'] in (locked['local'],'range') and 'best' in r['snapshot']])
    table('inference_cost.csv',times)
    table('bypass_2x2.csv',damage)
    table('paired_cases.csv',individual)
    save("evaluation.json",dict(selection_sha=init,healthy_rows=len(detail),pairs=len(individual),
        snapshots=len(weights),score_replay=True))

if __name__=='__main__': main()
