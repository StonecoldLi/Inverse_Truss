"""Audit the one locked run. 'record' saves the receipt, otherwise read only."""
from long_model import *
from long_plan import audit_prior
from long_prepare import assemble_long
from long_score import weights
def separate(x,F):
    # Independently form coarse restriction and transitions using four cell vertices and grid stencils.
    xy=x['xyz_m'][:,:2];n=len(xy)
    span=np.ptp(xy,0)
    uv=(xy-xy.min(0))/(span/4)
    ix=np.minimum(uv.astype(int),3);a=uv-ix
    p=np.zeros((n,25))
    for i,j in product(range(2),repeat=2):
        p[np.arange(n),5*(ix[:,0]+i)+ix[:,1]+j]=(a[:,0] if i else 1-a[:,0])*(a[:,1] if j else 1-a[:,1])
    w=span**(-2.)
    T=np.eye(25)
    for j in range(25):
        for k in range(25):
            dx=abs(k//5-j//5);dy=abs(k%5-j%5)
            if dx+dy==1:
                T[j,k]=.4*(dx*w[0]+dy*w[1])/sum(w)
                T[j,j]-=T[j,k]
    Gc=p.T/p.sum(0)[:,None]
    z=F.copy();z[:,x['fixed']]=0
    i,j=x['connectivity'].T
    e=(x['xyz_m'][j]-x['xyz_m'][i])/x['length_m'][:,None]
    stiff=x['E_Pa']*x['area_m2']/x['length_m']
    s=np.unique(x['fixed']//3);d=distance(x,s)
    top=np.unique(x['connectivity'][x['member_role']=='upper_chord'])
    sign=np.where(np.isin(np.arange(n),top),1.,-1.)
    A=np.zeros((5,5))
    for u in range(5):
        lo=max(0,u-1);hi=min(4,u+1)
        A[u,lo]=-1/(hi-lo);A[u,hi]=1/(hi-lo)
    out=[[],[],[]]
    for r in [2,8]:
        c=(np.linalg.matrix_power(T,r)@Gc)@z.reshape(len(F),n,3)
        node=p@c;h=c[:,:,2].reshape(-1,5,5)
        slopes=np.stack([A@h,h@A.T,h*0],axis=-1).reshape(-1,25,3)
        for v in (node*[1,1,0],node*[0,0,1],(p@slopes)*sign[None,:,None],node*(.25+d/d.max())[None,:,None]):
            raw=v.reshape(len(F),-1)
            out[0].append(raw[:,x['free']]*(4*np.sqrt(n)/stiff.mean()))
            out[1].append(((v[:,j]-v[:,i])*e).sum(2)*np.sqrt(n)*stiff/stiff.mean())
            out[2].append(-raw[:,x['fixed']]*n/len(s))
    return [np.stack(y,-1) for y in out]
def audit():
    audit_prior()
    cfg=read(P/'plan.json');ready=read(P/'ready.json')
    assert cfg['old_D']==sha('D.json') and cfg['round']==1 and cfg['D_ref']=='B11' and cfg['trigger']==sha(P/'trigger.json')
    assert ready['plan']==sha(P/'plan.json') and len(ready['cache'])==148
    for k,h in ready['cache'].items():assert sha(P/'cache'/(k+'.npz'))==h
    for k,h in cfg['locked'].items():assert sha(P/k)==h
    assert read(P/'trigger.json')['A'] or read(P/'trigger.json')['B']
    V=assemble_long(sel);gaps=[];seen=0
    for s in seeds:
        r=read(P/f'runs/B11L_{s}.json');b=read(f'runs/B11_{s}.json')
        assert r['plan_sha']==sha(P/'plan.json') and r['measured_steps']==r['steps']==20000
        assert all(r[k]==b[k] for k in ['init_global','init_local','order_sha','fixed'])
        assert r['order_sha']==sha(f'orders/{s}.npz')
        count=np.bincount(load(f'orders/{s}.npz')['Hplus_index'].ravel())
        batch=[z for z in rows(P/'batch_pairs.csv') if int(z['seed'])==s]
        assert len(batch)==6500
        for i,v in enumerate(batch):
            assert int(v['index'])==i and int(v['count'])==count[i] and v['tag']==tr[i//50] and v['key']==keys[i%50]
            seen+=int(v['count'])
        z=load(P/f'runs/B11L_{s}.npz')
        assert int(z['step'])==20000 and len(z)==28 and all(np.isfinite(v).all() for v in z.values())
        assert sum(z['w'+str(i)][0].size for i in range(9))==12984
        log=rows(P/f'runs/B11L_{s}.csv')
        assert len(log)==200
        for j,v in enumerate(log):
            assert int(v['valid'])==612 and int(v['step'])==100*(j+1)
            results=validate([z['w'+str(i)][j] for i in range(9)],V)
            gaps.extend(abs(float(v[c])-results[c]) for c in ('template','primary','selection'))
        for m,c in [('best','selection'),('template_best','template')]:
            assert r[m]==int(min(log,key=lambda v:float(v[c]))['step'])
    assert max(gaps)<1e-10 and seen==960000
    direct=[];raw={};snap=weights()
    for t in dv:
        x=dev.inputs(t);F=x['F'];G=graph(x);y=dev.targets(t)
        z=o.code(G,F);C=separate(x,F);L=features(x,F)
        data=rows(P/'scores'/(t+'.csv'))
        lookup={(int(v['seed']),v['mode'],v['key']):v for v in data}
        assert len(data)==len(lookup)==486
        for info,W in snap:
            h=(z@W[0])*(1+np.tanh(G['g']@W[1]))
            gate4=1+.5*np.tanh(G['g']@W[5]).reshape(4,24)
            for j,(q,k,d) in enumerate(zip(Q,'UNT',o.FLOOR)):
                mix=np.concatenate((L[j],C[j]),axis=2)
                for layer in gate4:mix*=layer
                v=h@(W[2+j]@G[k].T)+mix@W[6+j]
                if q=='R':v-=F[:,x['fixed']]
                e=norm(v-y[q],axis=1)/np.maximum(norm(y[q],axis=1),d)
                for i,key in enumerate(evalkeys):
                    row=lookup[info['seed'],info['mode'],key]
                    assert row['valid']=='1' and int(row['step'])==info['step']
                    direct.append(abs(e[i]-float(row[q])))
        if t in sel:
            for v in data+rows('scores/'+t+'.csv'):
                if v['mode']=='fixed' and v['arm'] in ['B11L','B11','B00'] and v['key'] in inner+templates:
                    key=v['arm'],int(v['seed']),t,v['key']
                    assert key not in raw and v['valid']=='1' and v['step']=='20000'
                    raw[key]=[sum(float(v[q]) for q in Q)/3,float(v['N'])]
    assert len(direct)==43740 and max(direct)<1e-10 and len(raw)==5508
    def collect(a,k):return np.array([[[raw[a,s,t,l] for l in k] for t in sel] for s in seeds]).mean(2)
    for v in rows(P/'D.csv'):
        a,b=v['ref'],v['arm']
        e,f=collect(a,inner)[:,:,0],collect(b,inner)[:,:,0]
        gain=1-f.mean(1)/e.mean(1)
        t=collect(b,templates).mean((0,1))/collect(a,templates).mean((0,1))-1
        p95=np.quantile(f,.95,axis=1).mean()/np.quantile(e,.95,axis=1).mean()-1
        passed=np.median(gain)>=.05 and sum(gain>0)>=2 and max(*t,p95)<=.05
        assert int(v['paired'])==1836 and int(v['new_fail'])==0 and int(v['D'])==int(passed)
        assert abs(100*(e-f).mean()-float(v['delta_pp']))<1e-11
        for col,val in zip(['median_gain','template_degradation','template_N_degradation','parent_P95_degradation'],[np.median(gain),*t,p95]):
            assert abs(val-float(v[col]))<1e-11
    assert all(v['planned']==v['common']==v['all3'] and v['new_fail']=='0' for v in rows(P/'coverage.csv'))
    status=read(P/'pair_status.json')
    assert status['planned']==status['valid']==43740 and not status['failures'] and status['fixed_common']==4500
    buckets=defaultdict(dict)
    for r in rows(P/'distance_bins.csv'):
        key=r['tag'],r['arm'],int(r['seed']),r['key'],r['q']
        assert r['bin'] not in buckets[key]
        assert (r['RMSE']==r['contribution']=='')==(int(r['count'])==0)
        buckets[key][r['bin']]=r
    assert len(buckets)==5832 and all(len(v)==3 for v in buckets.values())
    far=defaultdict(list)
    for (t,a,s,h,q),group in buckets.items():
        vals=[group[k] for k in ('0-4','5-8','9+')]
        denom=max(float(vals[0]['truth_norm']),o.FLOOR[Q.index(q)])
        sq=[int(v['count'])*float(v['RMSE'] or 0.)**2/denom**2 for v in vals]
        assert abs(sum(sq)-float(vals[0]['total']))<1e-10
        if any(int(r['count']) for r in vals[1:]):
            far['any_far',q,s,a,t].append(sum(sq[1:]))
            if int(vals[0]['count']):far['both',q,s,a,t].append(sum(sq[1:]))
    for r in rows(P/'distance_summary.csv'):
        which=seeds if r['seed']=='mean' else [int(r['seed'])]
        for arm in ['B11','B11L','B11L_off']:
            groups=[far[r['scope'],r['q'],s,arm,t] for s in which for t in read(S/'02/plan.json')['cross']]
            assert sum(map(len,groups))==int(r['common_per_seed'])*len(which)
            assert abs(np.mean([np.mean(u) for u in groups])-float(r[arm+'_far']))<1e-10
    return dict(prior=700,draws=seen,checkpoints=600,selection_gap=float(max(gaps)),channels=len(direct),
        channel_gap=float(max(direct)),D_keys=len(raw),point_channel_model_keys=len(buckets),comparisons=3)
if __name__=='__main__':
    result=audit()
    if sys.argv[1:]==['record']:dump(P/'audit.json',result)
    else:assert read(P/'audit.json')==result
    print(result)

