"""Keep all B11 loss terms. Add only coarse blocks and local-coarse cross terms."""
from long_model import *
from arms03 import reverse
def assemble_long(tags):
    parts=defaultdict(list)
    for t in tags:
        old=load('stats/'+t+'.npz');v=load(P/'cache'/(t+'.npz'))
        for q in 'UNT':
            for k in ('x','y'):
                old[q+k]=np.concatenate((old[q+k],v[q+k]),axis=1)
            a=old[q+'l'];c=v[q+'cross'];b=v[q+'l']
            old[q+'l']=np.concatenate((np.concatenate((a,c),2),np.concatenate((c.transpose(0,2,1),b),2)),1)
        for k,b in old.items():parts[k].append(b)
    return {k:np.concatenate(v) for k,v in parts.items()}

def checks(t):
    x=dev.inputs(t,['C06','S350']);G=graph(x)
    W,_=long_init(11,G);base=init(11,G,True)
    a,b=x['F'];rng=np.random.default_rng(3104)
    c=np.zeros_like(a);c[x['fixed']]=rng.normal(0,100,len(x['fixed']))
    f=np.zeros_like(a);point=next(r for r in rows(S/'01/point_keys.csv') if r['tag']==t)
    f[int(point['dof0'])]=-1000
    F=np.stack([a,b,a+b,-a,2*a,c,0*a,f])
    y=predict_long(x,G,F,W)
    off=[v.copy() for v in W]
    for v in off[6:]:v[K:]=0
    restored=predict_long(x,G,F,off);orig=prediction(x,G,F,base)
    z,idx,rev=reverse(x,rng)
    reordered=predict_long(z,graph(z),F[:,idx],W)
    dist=reach(x,f);rec=[]
    for j,(q,v) in enumerate(zip(Q,y)):
        mask=dist[j]>4
        add=v[7]-restored[j][7]
        r=dict(tag=t,q=q,far=int(mask.sum()),coarse_far_norm=norm(add[mask]) if mask.any() else '',
               max_hop=float(dist[j][add!=0].max()) if (add!=0).any() else '')
        for k,p,s in [('zero',v[6],v[6]*0),('fixed',v[5],-c[x['fixed']] if j==2 else v[5]*0),('neg',v[3],-v[0]),
                      ('double',v[4],2*v[0]),('sum',v[2],v[0]+v[1]),('off',restored[j],orig[j]),
                      ('permutation',reordered[j][:,rev[j]],v)]:
            r[k]=check(p,s,(t,q,k))
        rec.append(r)
    return rec
def prepare_long():
    cfg=read(P/'plan.json')
    assert cfg['trigger']==sha(P/'trigger.json') and cfg['round']==1
    for k,v in cfg['locked'].items():assert sha(P/k)==v,k
    rec=[r for t in read(S/'02/plan.json')['cross'] for r in checks(t)]
    assert all(any(r['q']==q and r['far'] and r['coarse_far_norm']>0 for r in rec) for q in Q)
    table(P/'algebra.csv',rec)
    hashes={};topology=[];audit=[]
    for i,t in enumerate(tr+sel):
        view=train if t in tr else select
        x=view.inputs(t);F=x['F'];G=graph(x)
        p,m,T=coarse_map(x)
        topology.append(dict(tag=t,nodes=len(p),coarse=len(T),mass_min=min(m),unity_error=max(abs(p.sum(1)-1)),
                             interpolation=digest(p),transition=digest(T),min_T8=np.linalg.matrix_power(T,8).min()))
        L=features(x,F);C=coarse(x,F)
        # Targets enter only the supervised objective or validation, after features are fixed.
        Y=view.targets(t)
        parts={}
        for j,q in enumerate('UNT'):
            cv=C[j].transpose(0,2,1)
            b=Y[Q[j]]+(F[:,x['fixed']] if j==2 else 0)
            parts[q+'x']=cv@G[q];parts[q+'y']=np.einsum('bki,bi->bk',cv,b)
            parts[q+'l']=cv@C[j];parts[q+'cross']=L[j].transpose(0,2,1)@C[j]
        path=P/'cache'/(t+'.npz')
        pack(path,**parts);hashes[t]=sha(path)
        if t in tr and t==next(u for u in tr if u.split('_')[1:3]==t.split('_')[1:3]):
            w,_=long_init(11,G)
            pred=predict_long(x,G,F,w,[np.concatenate((l,c),2) for l,c in zip(L,C)])
            err=np.column_stack([norm(y-Y[q],axis=1)/np.maximum(norm(Y[q],axis=1),d) for y,q,d in zip(pred,Q,o.FLOOR)])
            Z=assemble_long([t]);delta=abs(loss(w,Z,np.arange(50),False)-err).max()
            assert delta<1e-10
            ids=np.r_[0:4,38:50];val,grad=loss(w,Z,ids)
            assert abs(val-(err[ids]**2).mean())<1e-10
            rng=np.random.default_rng(3401)
            for k in range(5,9):
                direction=np.zeros_like(w[k])
                if k==5:
                    mask=direction.reshape(len(G['g']),H,K+extra)[:,:,K:]
                else:mask=direction[K:]
                mask[:]=rng.standard_normal(mask.shape)
                analytic=np.sum(grad[k]*direction)
                a=[]
                for h in (-1e-6,1e-6):
                    v=w.copy();v[k]=w[k]+h*direction
                    a.append(loss(v,Z,ids)[0])
                diff=abs((a[1]-a[0])/2e-6-analytic)/max(1.,abs(analytic))
                assert diff<1e-7,(t,k,diff)
                audit.append(dict(tag=t,block=k,channel_diff=delta,grad_diff=diff,derivative=analytic))
        if i%25==0:print('cache',i+1,t,flush=True)
    assert len(hashes)==148 and len(audit)==36
    table(P/'training_checks.csv',audit);table(P/'topology.csv',topology)
    dump(P/'ready.json',dict(passed=True,plan=sha(P/'plan.json'),cache=hashes))
if __name__=='__main__':prepare_long()

