"""One seed, one independent model. Selection only uses allowed development fold for this output."""
net=initial(arm)
require_check(arm,net)
assert sha('selection/labels.csv')==cfg['selection']
adr=D/'weights'/str(seed)/arm
assert not adr.exists(),adr
adr.mkdir(parents=True)
tic=time.perf_counter()
cache={}
for g in ids[:25]:
    x,y,t=read_graph(g,True)
    cache[g]=(graph(x),{k:q[:80] for k,q in y.items()},t)
hold={}
sel=read('selection/labels.csv')
for g in ids[25:]:
    v=[q for q in sel if q['g']==g];f=int(v[0]['eval_fold'])
    assert len(v)==24 and (f+2)%3==(int(g)-25)%3
    x,y,_=read_graph(g)
    hold[g]=(f,graph(x),packet(y,[int(q['row']) for q in v]),ft(np.array([int(q['i']) for q in v]),torch.long),ft(np.array([float(q['d']) for q in v]),torch.float32))
optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,foreach=False)
def save(p):
    with p.open('xb') as fp:torch.save(net.state_dict(),fp)
save(adr/'start.pt')
dump(adr/'start.json',dict(time=now(),bound=bound,pre=log['preflight'],delta_inputs=log['delta_inputs'],seed=seed,arm=arm,source=sha('fit.py'),
                 params=sum(t.numel() for t in net.parameters()),initial=weight(net),file=sha(adr/'start.pt'),prep_ms=ms(tic),threads=threads()))
@torch.no_grad()
def validate(active):
    net.eval()
    out={f:[] for f in active}
    for g,(f,h,w,i,d) in hold.items():
        if f not in active:continue
        total=0.
        for j in range(0,24,8):
            chunk={k:v[j:j+8] for k,v in w.items()}
            pred=net(h,chunk)[arm]
            total+=float(loss(arm,pred,i[j:j+8],d[j:j+8]))/3
        assert math.isfinite(total)
        out[f].append((g,total))
    net.train()
    return out
rng=np.random.default_rng(seed)
order=[f'{j:02}' for _ in range(400) for j in rng.permutation(25)]
rng=np.random.default_rng([seed,1])
best={};stale=[0]*3;active=set(range(3));traces=[]
n=2 if arm=='Balanced' else 1
start=time.perf_counter()
with (adr/'curve.csv').open('x',encoding='utf-8-sig',newline='') as file:
    wr=csv.writer(file);wr.writerow('step g slots health loss grad ms peak_bytes'.split())
    for step,g in enumerate(order,1):
        t0step=time.perf_counter()
        h,y,t=cache[g]
        ix=np.r_[rng.choice(np.flatnonzero(t['i']<0),n,replace=False),rng.choice(np.flatnonzero(t['i']>=0),4-n,replace=False)]
        rng.shuffle(ix)
        i,d=sample(t,ix)
        optimizer.zero_grad(set_to_none=True)
        pred=net(h,packet(y,ix))[arm];v=loss(arm,pred,i,d)
        assert torch.isfinite(v)
        v.backward()
        grad=float(nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True))
        optimizer.step()
        wr.writerow((step,g,'|'.join(map(str,ix)),n,float(v.detach()),grad,ms(t0step),peak()))
        if step%250:continue
        file.flush()
        tic=time.perf_counter()
        values=validate(active)
        duration=ms(tic)
        saved=False
        for f in sorted(active):
            vs=values[f];assert len(vs)==10
            avg=float(np.mean([v for g,v in vs]))
            if f not in best or avg<best[f]['metric']:
                stale[f]=0
                fn=adr/(str(step)+'.pt')
                if not saved:save(fn);saved=True
                best[f]=dict(metric=avg,step=step,sha=sha(fn),weight=weight(net))
            else:stale[f]+=1
            traces.append(dict(step=step,eval_fold=f,selection_fold=(f+2)%3,loss=avg,best_step=best[f]['step'],stale=stale[f],
                graphs='|'.join(g for g,v in vs),each='|'.join(map(str,[v for g,v in vs])),all_active_ms=duration,active=len(active)))
            if stale[f]==8 or step==cfg['max_steps']:active.remove(f)
        print(arm,seed,step,[best[f]['step'] for f in range(3)],round(ms(start)*.001,2),flush=True)
        if not active:break
assert len(best)==3 and not active
table(adr/'selection.csv',traces)
summary=dict(arm=arm,seed=seed,steps=step,seconds=ms(start)*.001,preflight=log['preflight'],bound=bound,initial=sha(adr/'start.json'),
             train=sha(adr/'curve.csv'),validation=sha(adr/'selection.csv'),best=best,threads=threads(),peak=peak())
dump(adr/'done.json',summary);seal(adr/'done.json')
log.update(steps=step,record=sha(adr/'done.json'))
