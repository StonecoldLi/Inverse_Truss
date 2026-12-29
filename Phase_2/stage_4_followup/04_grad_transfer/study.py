"""Known 10% stiffness reduction. Healthy bases frozen vs rebuilt; independent central differences."""
from gradient import *
from measures import pressure
import gc
def grad_measures(g,ref):
    L=norm(g);R=norm(ref);ix=np.argsort(-abs(g),kind='stable')[:10];jy=np.argsort(-abs(ref),kind='stable')[:10]
    return dict(rel=relative(g,ref),cosine=g@ref/max(L*R,1e-35),magnitude=L/R,
       top10=len(set(ix)&set(jy)),sign_hits=int((g*ref>0).sum()),bars=len(g),FE_norm=R,model_norm=L)
def lift(t,m,x,prof,models,learned):
    h0=dict(tag=t);B,C,k,K=system(x);lu=factor(K)
    data=(B,C,k,K);v,err={},[]
    # Gradient for unchanged V and for regenerated V.
    for name,seed,net in [('V4',0,None),('V64',0,None)]+[('Learned',s,net) for s,net in learned.items()]:
        diag={};V=build_basis(x,data,name,net,diag)
        v[name+'_fix',seed]=V
        assert diag.get('moment_error',0)<1e-8
    gradients={('FE',0):direct_grad(x,m,*data,lu)}
    for key,z in v.items():gradients[key]=direct_grad(x,m,*data,lu,z)
    ad=phys_grad(x,m,learned)
    for (name,s),q in ad.items():
        assert abs(q[0]-gradients[name+'_fix',s][0])<1e-9
        gradients[name+'_new',s]=q
    gc.collect()
    for s,net in models.items():gradients['GNN',s]=data_grad(x,m,net)
    W=b11_weights()
    g0=load(DEV/'grad_all.npz')
    assert relative(gradients['FE',0][1],g0[t+'_FE'][0])<1e-8
    assert np.array_equal(g0[t+'_members'],prof)
    for s,q in b11_grad(x,m,t,g0,W).items():gradients['B11',s]=q
    # One geometry-seeded Rademacher direction and two step sizes. M and G share stiffness.
    vec=np.random.default_rng(200008+int(m)).choice([-1.,1.],len(k));shift=df_for(x,vec)
    def evaluate(z):
        sd=system(z);pr={('FE',0):exact(z)}
        for key,Q in v.items():pr[key]=ritz(z,z['F'],Q,*sd)
        for name in ('V4','V64'):
            Q=build_basis(z,sd,name);pr[name+'_new',0]=ritz(z,z['F'],Q,*sd)
        T,en,des=trial(z,sd)
        for s,net in learned.items():
            with torch.no_grad():a,U=net(ten(des[None]),ten(en[None]))
            Q=T[:,:54]+a.item()*T[:,54:108]+T[:,108:]@U.numpy()[0]
            pr['Learned_new',s]=ritz(z,z['F'],Q,*sd)
        for s,net in models.items():pr['GNN',s]=predict(net,z)
        for s,p in b11_prediction(z,W).items():pr['B11',s]=p
        return pr
    for h in (1e-4,2e-5):
        pm=[]
        for f in (h,-h):
            pm.append(evaluate(dict(x,area_m2=x['area_m2']*(1+f*vec),F=np.vstack([x['F'],x['F'][0]+f*shift]))))
        for (name,seed),q in gradients.items():
            for j,mode in enumerate('MG'):
                fd=(pm[0][name,seed][0][j,m]-pm[1][name,seed][0][j,m])/(2*h)
                analytic=q[j+1]@vec
                err.append(dict(tag=t,arm=name,seed=seed,mode=mode,h=h,fd=fd,analytic=analytic,abs_m=abs(fd-analytic),
                      scaled=abs(fd-analytic)/max(1e-12,norm(q[j+1])),relative=abs(fd-analytic)/max(1e-12,abs(analytic))))
    return gradients,err,evaluate
def runone(t,rs,models,learned,folder):
    lib=view('dev');ids=lib.ids(t);x=lib.inputs(t,['C06']);m=int(rs[0]['target_row'])
    mids=ids['member_ids'].astype(int);obs=int(rs[0]['obs'])
    assert int(ids['node_ids'][x['free'][m]//3])==obs
    folder.mkdir(parents=True,exist_ok=True)
    tm=time.perf_counter()
    grads,err,evaluate=lift(t,m,x,mids,models,learned)
    table(folder/'fd.csv',err)
    worst=max(q['scaled'] for q in err if q['h']==2e-5)
    print(t,'gradient',round(time.perf_counter()-tm,1),'s','FD',worst,flush=True)
    assert worst<1e-4
    g=[];data={'ids':mids}
    for (arm,seed),q in grads.items():
        for j,mode in enumerate('MG',1):
            data[f'{arm}_{seed}_{mode}']=q[j]
            g.append(dict(tag=t,obs=obs,mode=mode,arm=arm,seed=seed,y=q[0],**grad_measures(q[j],grads['FE',0][j])))
    table(folder/'gradient.csv',g);np.savez(folder/'vectors.npz',**data)
    base,sd=exact(x,return_lu=True);crit=pressure(base[1][0],base[1][0])[0]
    assert abs(base[0][0,m]-grads['FE',0][0])<1e-10
    # Verify each full model at the healthy state.
    health=evaluate(dict(x,F=np.vstack([x['F'],x['F']])))
    for key,v in health.items():
        assert abs(v[0][0,m]-grads[key][0])<1e-9
    values=[];pairs=[];rank=[];z=x['free']%3==2
    for r in rs:
        h0=dict(tag=t,obs=obs,role=r['role'],range=r['range'],pair=int(r['pair']),id1=int(r['id1']),id2=int(r['id2']))
        paired=defaultdict(list)
        for q in [1,2]:
            mid=h0[f'id{q}'];i,=np.flatnonzero(mids==mid)
            y=changed(x,i);res=evaluate(y)
            true,du,chi=rank_batch(x,i,*sd,base)
            for j,mod in enumerate('MG'):
                a=dict(h0,member=mid,mode=mod,hops=int(r[f'hops{q}']))
                E=[relative(v[j],w[j],f) for v,w,f in zip(res['FE',0],true,FLOOR)]
                actual=res['FE',0][0][j]-base[0][0]
                rank.append(dict(a,chi=chi,denom=1-.1*chi,u_rel=E[0],N_rel=E[1],R_rel=E[2],delta_rel=relative(actual,du[j]),delta_abs=norm(actual-du[j]),df_N=norm(y['F'][j]-x['F'][0])))
                assert max(E)<1e-8 and rank[-1]['delta_abs']<1e-9 and 0<=chi<=1+1e-9
                d0=du[j,m];ref=du[j,z]
                for (arm,seed),P in res.items():
                    d=P[0][j,m]-grads[arm,seed][0]
                    dz=(P[0][j]-health[arm,seed][0][0])[z]
                    if arm=='FE':d=d0;dz=ref
                    obs_valid=abs(d0)>1e-12
                    B=np.maximum(np.maximum(-true[1][j,crit],0)-np.maximum(-P[1][j,crit],0),0)
                    values.append(dict(a,arm=arm,seed=seed,truth_mm=d0*1000,pred_mm=d*1000,
                         sign=int(d*d0>0) if obs_valid else '',abs_error_mm=abs(d-d0)*1e3,
                         amp_error=abs(abs(d)-abs(d0))/abs(d0) if obs_valid else '',
                         signed_error=abs(d-d0)/abs(d0) if obs_valid else '',valid=int(obs_valid),
                         z_error=relative(dz,ref),z_rmse_um=1e6*norm(dz-ref)/np.sqrt(len(ref)),B_kN=B.mean()/1000,
                         linearized_mm=-100*grads[arm,seed][j+1][i]))
                    paired[arm,seed,mod].append((d0,d))
        for (arm,seed,mod),p in paired.items():
            (f1,y1),(f2,y2)=p;f=f1-f2;y=y1-y2
            valid=abs(f)>max(1e-12,1e-8*max(abs(f1),abs(f2)))
            dist=abs(y)>max(1e-12,1e-8*max(abs(y1),abs(y2)))
            pairs.append(dict(h0,mode=mod,arm=arm,seed=seed,fe_diff_mm=1000*f,pred_diff_mm=1000*y,
                fe_distinct=int(valid),pred_distinct=int(dist),ordered=int(dist and f*y>0) if valid else '',
                pair_error=abs(f-y)/abs(f) if valid else ''))
    for name,items in [('pairs',pairs),('responses',values),('rank_check',rank)]:table(folder/(name+'.csv'),items)
    dump(folder/'done.json',dict(tag=t,seconds=time.perf_counter()-tm,gradients=len(g),members=len(rs)*2,records=len(values),fd_max=worst))
    print('done',t,round(time.perf_counter()-tm,2),'s',flush=True)
def main():
    selector=jread(GRAD/'design.json');assert sha(GRAD/'pairs.csv')==selector['hash']
    groups=defaultdict(list)
    for r in read(GRAD/'pairs.csv'):groups[r['tag']].append(r)
    assert len(groups)==9
    models={s:getmodel(NET/f'net_{s}.pt') for s in SEEDS}
    learned={s:restore(BAS/f'net_{s}.pt') for s in SEEDS}
    for t,r in groups.items():
        folder=GRAD/'graphs'/t
        if not (folder/'done.json').exists():runone(t,r,models,learned,folder)
        if '--first' in sys.argv:return
    for name in ('fd','gradient','pairs','responses','rank_check'):
        rows=[r for tag in groups for r in read(GRAD/'graphs'/tag/(name+'.csv'))]
        table(GRAD/('pair_scores.csv' if name=='pairs' else name+'.csv'),rows)
    print('complete',sum(jread(GRAD/'graphs'/t/'done.json')['seconds'] for t in groups),flush=True)
if __name__=='__main__':main()
