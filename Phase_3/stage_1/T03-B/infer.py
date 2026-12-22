"""One model at a time. Emit physical IDs. No targets, raw readings, selection labels or offline truth."""
from collections import defaultdict
import gc
def net_for(f):
    rec=state['best'][str(f)]
    md=initial(arm);require_check(arm,md)
    p=adr/(str(rec['step'])+'.pt')
    assert sha(p)==rec['sha']
    md.load_state_dict(ftload(p));md.eval()
    assert weight(md)==rec['weight']
    return md
adr=D/'weights'/str(seed)/arm
assert sha(adr/'done.json')==(adr/'done.json.sha256').read_text()
state=obj(adr/'done.json')
assert state['bound']==bound and state['arm']==arm and state['seed']==seed
predfile=D/'nn'/(str(seed)+'_'+arm+'.csv')
assert not predfile.exists()
tm=time.perf_counter()
nets=[net_for(f) for f in range(3)]
log.update(weights=sha(adr/'done.json'),inference=sha('infer.py'),setup_ms=ms(tm))
def text(a):return '|'.join(map(str,a))
def decode(vals,member,method):
    score=float(vals['score'][0]);logits=vals['logits'][0].numpy().astype(float)
    assert np.all(np.isfinite(logits)) and 0<=score<=1
    order=np.argsort(-logits);v=-logits[order];bound=1e-7+np.max(abs(v))*1e-10
    ends=[];j=0
    for i in range(50 if method=='B' else 3):
        if j>=min(len(v),50 if method=='B' else 3):break
        j=int(np.searchsorted(v,v[j]+bound,'right'))
        ends.append(j)
    limit=lambda k:max([0]+[e for e in ends if e<=k])
    sel=order[:limit(3)]
    amp=vals['d'][0,sel].numpy().astype(float)
    assert np.isfinite(amp).all() and np.all((amp>=0)&(amp<=.800001))
    count=int(sum(amp>.8));amp=amp.clip(0,.8)
    one=ends[0]==1
    row=dict(score=score,group_n=ends[0],tol_ok=1,candidates=len(v),screen='',prob=score,top=text(member[sel]),first=member[sel[0]] if one else '',
             rate=amp[0] if one else '',amplitudes=text(amp),lo=float(vals['lo'][0,sel[0]]) if one else '',
             hi=min(.8,float(vals['hi'][0,sel[0]])) if one else '',over=count,order50='',mass50='',k10='',ends10='',k95='',k99='')
    if method=='B':
        w=np.exp(v[0]-v);mass=np.cumsum(w[:limit(50)])/w.sum()
        reach=lambda x:next((e for e in ends if e<=50 and mass[e-1]>=x),0)
        row.update(order50=text(member[order[:limit(50)]]),mass50=text(mass),k10=limit(10),
            ends10=text([k for k in ends if k<=10]),k95=reach(.95),k99=reach(.99))
    return row
req=defaultdict(list)
for q in read('requests.csv'):req[q['g']].append((int(q['row']),int(q['eval_fold'])))
assert set(req)==set(ids) and sum(map(len,req.values()))==4381
methods=[arm]+(['Mask','Shuffle'] if arm=='B' else [])
preds={k:[] for k in methods};prep=[];eqs=[]
rng=np.random.default_rng(seed)
with torch.no_grad():
    for g in ids:
        tick=time.perf_counter()
        x,y,_=read_graph(g)
        with np.load(A/'registry'/(g+'.npz'),allow_pickle=False) as z:member=z['member_ids']
        h=graph(x)
        prep.append(dict(g=g,method=arm,seed=seed,setup_ms=ms(tick),rods=len(member),points=len(x['pick'])))
        ix,f=req[g][0]
        eqs.extend(invariance(nets[f],x,y,[ix],g,rng,'after'))
        for j,f in req[g]:
            for method in methods:
                tic=time.perf_counter()
                w=packet(y,[j])
                if method in ('Mask','Shuffle'):w=alter(w,method)
                r=results(arm,nets[f](h,w)[arm])
                row=decode(r,member,method)
                preds[method].append(dict(g=g,row=j,method=method,seed=seed,eval_fold=f,**row,ms=ms(tic)))
        if g in ('24','39','54'):print(seed,arm,g,len(preds[arm]),flush=True)
gc.collect()
for k,rows in preds.items():
    assert len(rows)==4381 and all(np.isfinite(r['ms']) for r in rows)
    dest=D/'nn'/(str(seed)+'_'+k+'.csv')
    table(dest,rows);seal(dest)
out='nn/'+str(seed)+'_'+arm
table(out+'_setup.csv',prep);table(out+'_invariance.csv',eqs)
log.update(files={k:sha('nn/'+str(seed)+'_'+k+'.csv') for k in methods},checks=len(eqs),equivariance=max(r['max_error'] for r in eqs))
