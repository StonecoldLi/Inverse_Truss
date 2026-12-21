"""Summaries and raw endpoint validation. Uses only archived data or 01 outputs."""
from a1 import *

def endpoint_fields():
    out=[];env=[]
    ep=index([r for r in rows(OUT/'endpoints.csv') if r['role']=='select18'],
             lambda r:(int(r['seed']),r['mode'],int(r['cap']),r['tag']))
    assert len(ep)==3*4*18
    keys=list(product(seeds,['fixed','best'],[10000,20000]))
    models={}
    for s in seeds:
        pre=saved('0a',s)
        with np.load(OUT/f'continuation/{s}.npz') as z:
            for sid,m,c in keys:
                if s!=sid:continue
                step=int(ep[s,m,c,select[0]]['step'])
                models[s,m,c]=(step,[w[step//100-1] for w in pre] if step<=10000
                    else [z[f'w{i}'][step//100-101] for i in range(5)])
    floors=index([r for r in rows(OUT/'projection.csv') if r['arm']=='0a' and r['group']=='combo'],lambda r:(r['tag'],r['load']))
    for t in select:
        x,k,G,F,Y=data(t)
        F=F[8:];Y=[v[8:] for v in Y]
        for s,m,c in keys:
            step,w=models[s,m,c]
            r=ep[s,m,c,t]
            assert step==int(r['step'])
            ctx=dict(**info(t),group='combo',arm='0a',method=m+str(c),seed=s,step=step)
            pred=o.predict(G,w,F,x,k)
            e=add_rows(out,env,ctx,o.C,x,k,F,Y,pred)
            close(e.mean(0),[float(r[q]) for q in codes])
            close(e.mean(),float(r['E']))
            assert np.min(e-np.array([[float(floors[t,l][q]) for q in codes] for l in o.C]))>=-1e-9
    assert len(out)==6480
    table('endpoint_fields.csv',out)
    table('envelope_a3.csv',env)

def v(a,key):return np.array([float(r[key]) for r in a])
def summarize():
    summary=[];pairs=[]
    for scope,paths in [('A1',['projection.csv','actual.csv']),('A2',['a2_fields.csv']),('A3',['endpoint_fields.csv'])]:
        g=defaultdict(list)
        for p in paths:
            for r in rows(OUT/p):
                domains=['all']
                if scope=='A1':
                    domains.extend([r['scale'],'ID' if r['scale']<='S3' else 'OOD'])
                for d in domains:
                    g[d,r['group'],r['arm'],r['method'],r.get('seed','')].append(r)
        for (d,group,arm,method,s),a in g.items():
            parent=defaultdict(list)
            for r in a:parent[r['tag']].append(r)
            planned={'basis':set(o.B),'combo':set(o.C),'point':{f'P{i:02d}' for i in range(1,25)}}[group]
            assert all(set(index(z,lambda r:r['load']))==planned for z in parent.values())
            rec=dict(scope=scope,domain=d,group=group,arm=arm,method=method,seed=s,parents=len(parent),
                planned=len(parent)*len(planned),success=len(a),failed=0,
                graph_P95_E=np.quantile([v(z,'E').mean() for z in parent.values()],.95))
            for q in 'uNRE':
                a0=v(a,q)
                rec.update({q+'_mean':a0.mean(),q+'_median':np.median(a0),q+'_P95':np.quantile(a0,.95),
                    q+'_max':max(a0),q+'_MS':np.mean(a0**2)})
                if q!='E':
                    rec['mean_RMSE_'+q]=v(a,'rmse_'+q).mean()
                    for key in ('near_','hit2_','hit99_','joint_'):
                        rec[key+q]=int(v(a,key+q).sum())
            for key in ('equil','reaction','constitutive','MS'):rec[key]=v(a,key).mean()
            summary.append(rec)
            if scope=='A1' and method=='A1' and d in ('all','ID','OOD'):
                tt=sorted(parent)
                b=boot(tt)
                diff=np.array([np.mean(v(parent[t],'actual_MS')-v(parent[t],'MS')) for t in tt])
                lo,hi=interval(diff,b)
                pairs.append(dict(arm=arm,group=group,domain=d,parents=len(tt),
                    actual_MS=v(a,'actual_MS').mean(),A1_MS=rec['MS'],diff_MS=diff.mean(),lo=lo,hi=hi))
    table('summary.csv',summary)
    table('a1_pairs.csv',pairs)
    r=[a for a in rows(OUT/'rank.csv') if float(a['tol'])==1e-12]
    comp=[]
    for group,q in product(['combo','basis','point'],['u','N','R','avg']):
        subset=[a for a in r if a['group']==group and (q=='avg' or a['channel']==q)]
        assert len(subset)==(27 if q=='avg' else 9)
        for s in ('11','29','47','mean'):
            total=v(subset,'actual_MS'+('_'+s if s!='mean' else '')).mean()
            a1,enc,a2=[v(subset,k).mean() for k in ('A1_MS','encoding_MS','A2_MS')]
            close(a1+enc,a2,1e-11)
            comp.append(dict(group=group,channel=q,seed=s,parents=9,loads_per_parent=subset[0]['n'],
                output_MS=a1,encoding_MS=enc,A2_MS=a2,actual_MS=total,remainder_MS=total-a2,
                output_share=a1/total,encoding_share=enc/total,remainder_share=(total-a2)/total))
    table('decomposition.csv',comp)
if __name__=='__main__':
    endpoint_fields()
    summarize()
