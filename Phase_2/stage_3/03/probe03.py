from engine03 import *
from bounds03 import bounds
def rss():return psutil.Process().memory_info().peak_wset/2**20
def pilot_indices(tags,t):
    # Bind both single-graph probes to the same block in assemble(tags).
    assert len(tags)==len(set(tags)) and t in tags and list(train.keys(t))==keys
    offset=len(keys)*tags.index(t)
    fit=np.full(16,offset+keys.index('C06'))
    return fit,offset+np.r_[0,13,37:50,7]

def probe():
    assert read('bounds_gate.json')['bounds']==sha('far_bounds.csv')
    tags=tr[:25];Z=assemble(tags);V=assemble(sel)
    I=order(25,11,1000,tags)
    t='train_C1_S3_10';x=train.inputs(t);G=graph(x);Y=train.targets(t);F=x['F']
    b=keys.index('C06');fit,test=pilot_indices(tags,t)
    out=[];probes=[];history=[];diag=[]
    for j,q in enumerate(Q):
        y=Y[q][b];y=y+F[b,x['fixed']] if q=='R' else y
        rank,err,qr,r=bounds(G['UNT'[j]],y)
        out.append(dict(tag=t,key='C06',q=q,den=norm(Y[q][b]),rank10=rank[0],rank12=rank[1],rank14=rank[2],
            e10=err[0]/norm(Y[q][b]),e12=err[1]/norm(Y[q][b]),e14=err[2]/norm(Y[q][b]),qr=qr/norm(Y[q][b])))
    table('pilot_projection.csv',out)
    for arm in A:
        local=arm[1]=='1';O=I[int(arm[2])]
        W=init(11,G,local)
        # Compare loss, derivative and split gradients before the timed prefix.
        local_rows=test%len(keys)
        assert len(test)==16
        pred=prediction(x,G,F[local_rows],W,explicit=True)
        e=np.stack([norm(p-Y[q][local_rows],axis=1)/np.maximum(norm(Y[q][local_rows],axis=1),o.FLOOR[j]) for j,(p,q) in enumerate(zip(pred,Q))],1)
        val,g=loss(W,Z,test)
        diff=check(loss(W,Z,test,False),e,arm)
        rng=np.random.default_rng(5103);dr=[rng.standard_normal(w.shape) for w in W]
        dot=sum((a*v).sum() for a,v in zip(g,dr))
        vals=[loss([w+h*d for w,d in zip(W,dr)],Z,test)[0] for h in [-1e-7,1e-7]]
        grad_error=abs((vals[1]-vals[0])/2e-7-dot)/max(abs(dot),1e-8)
        assert grad_error<1e-5 and abs(val-np.mean(e**2))<1e-10
        for q in range(5,len(W)):
            d=np.zeros_like(W[q]);pos=np.unravel_index(np.argmax(abs(g[q])),d.shape);d[pos]=1
            fd=[]
            for h in (-1e-6,1e-6):
                trial=W.copy();trial[q]=W[q]+d*h
                fd.append(loss(trial,Z,test)[0])
            assert abs((fd[1]-fd[0])/2e-6-g[q][pos])<1e-7
        opt=legacy.Adam(W);tm=now()
        for i in O[:20]:step(opt,Z,i)
        warm=now()-tm;tm=now()
        for i in O[20:120]:step(opt,Z,i)
        steady=now()-tm
        opt=legacy.Adam(init(11,G,local));tm=now();train_s=valid_s=0
        for h,i in enumerate(O,1):
            start=now();l=step(opt,Z,i);train_s+=now()-start
            if h%100==0:
                start=now();row=validate(opt.W,V);valid_s+=now()-start
                history.append(dict(arm=arm,step=h,loss=l,**row))
        elapsed=now()-tm
        idx=np.arange(25)[:,None]*50+np.arange(8,38)
        trainE=loss(opt.W,Z,idx.ravel(),False).mean()
        single=legacy.Adam(init(11,G,local))
        e0=loss(single.W,Z,fit,False)[0]
        for _ in range(1000):step(single,Z,fit)
        e1=loss(single.W,Z,fit,False)[0]
        if not local:assert all(v>=a['e12']-1e-9 for a,v in zip(out,e1))
        diag.append(dict(arm=arm,seed=11,tag=t,key='C06',steps=1000,E0=e0.mean(),E1=e1.mean(),
            **{f'{q}_{h}':err[j] for j,q in enumerate(Q) for h,err in [(0,e0),(1000,e1)]},objective_diff=diff,grad_rel=grad_error))
        probes.append(dict(arm=arm,scope='pilot25',device='CPU FP64',warm_steps=20,warm_s=warm,steady_steps=100,steady_s=steady,
            measured_ms=steady*10,steps=1000,reset=1,train_s=train_s,validation_s=valid_s,total_s=elapsed,peak_host_MiB=rss(),
            accelerator='unused',vram_MiB='NA',micro=16,effective=16,train_template=trainE,dev_template=row['template'],gap=row['template']-trainE,
            dev_primary=row['primary'],projected20k_s=20*elapsed))
        print(arm,steady,elapsed,e0.mean(),e1.mean(),flush=True)
    table('pilot_history.csv',history);table('single_fit.csv',diag)
    for t in sample:
        for arm in A:
            # Independent temporary state, no validation labels, no optimizer.
            t0=now();x=dev.inputs(t);read_s=now()-t0
            F=x['F'][:16].copy()
            start=now();G=graph(x);build_s=now()-start
            W=init(3104,G,arm[1]=='1')
            dummy={q:np.ones((16,len(G[k])))*a for q,k,a in zip(Q,'UNT',[.001,1000,1000])}
            start=now();p=prediction(x,G,F,W);forward=now()-start
            start=now();cache=stats(x,F,dummy,len(W)>5);precomp=now()-start
            for micro in [16,4]:
                J=np.arange(16)
                def accumulation(back):
                    grad=[np.zeros_like(w) for w in W];st=now()
                    for r in J.reshape(-1,micro):
                        tmp=loss(W,cache,r,back)
                        if back:
                            for v,d in zip(grad,tmp[1]):v+=d*(micro/16)
                    return now()-st,grad
                accumulation(True)
                predtime=np.median([accumulation(False)[0] for _ in range(10)])
                samples=[accumulation(True) for _ in range(10)]
                joint=np.median([row[0] for row in samples])
                gr=samples[0][1]
                if micro==16:g0=gr
                else:check(np.concatenate([a.ravel() for a in gr]),np.concatenate([a.ravel() for a in g0]),'accumulation')
                probes.append(dict(arm=arm,scope=t,device='CPU FP64',peak_host_MiB=rss(),accelerator='unused',vram_MiB='NA',
                    micro=micro,effective=16,read_s=read_s,graph_s=build_s,forward16_s=forward,prepare16_s=precomp,
                    cached_score_s=predtime,cached_loss_grad_s=joint,updates=0,targets='synthetic',slots='first16_dev'))
            del W,cache,samples,gr,g0,p
    table('cost_probe.csv',probes)
    prev=[r for r in rows(S/'01/budget_steps.csv') if r['mode']=='fixed']
    gain=[1-float(prev[i+1]['E'])/float(prev[i]['E']) for i in range(0,6,2)]
    affordable=all(a['peak_host_MiB']<2048 for a in probes) and sum(a.get('projected20k_s',0)*3 for a in probes)<3600
    budget=20000 if affordable and np.median(gain)>=.05 and sum(g>0 for g in gain)>=2 else 10000
    dump('budget.json',dict(steps=budget,gain=gain,affordable=affordable,cost_sha=sha('cost_probe.csv'),A=read('bounds_gate.json')['A'],
        projected_serial_s=sum(a.get('projected20k_s',0)*3 for a in probes),optimizer='Adam',lr=.001,batch=16,device='CPU FP64',
        seeds=seeds,arms=A,model=sha('model03.py'),engine=sha('engine03.py'),D='fixed, 18 ID, B00',selection='0.5 template + 0.5 inner every 100 updates'))
if __name__=='__main__':probe()

