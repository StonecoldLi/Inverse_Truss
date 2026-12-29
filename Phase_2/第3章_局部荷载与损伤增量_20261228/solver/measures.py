"""Scores for fixed development keys, pressure underprediction, envelopes, reciprocity."""
from core import *
GROUPS={'template':list(range(30)),'coeff':list(range(30,34)),'inner':[34,35,38,39],
        'snow':[34,35],'wind':[38,39],'outer':[36,37,40,41],'outer_S':[36,37],'outer_W':[40,41],
        'local':[42,43,44,45],'patch':[42,43],'point':[44,45],'Y':[46,47,48,49],
        'Y_S':[46,47],'Y_W':[48,49],'aux':[50,51,52,53],'all50':list(range(50))}
def vrel(a,b,e=1e-12):
    return norm(a-b,axis=1)/np.maximum(norm(b,axis=1),e)
def numeric(Y,P):
    out={}; hits=[]
    for q,y,p,floor in zip('uNR',Y,P,FLOOR):
        assert y.shape==p.shape and np.isfinite(p).all()
        d=norm(y,axis=1);bias=norm(p-y,axis=1)
        z=bias/np.maximum(d,floor);cen=norm(y-y.mean(1)[:,None],axis=1)
        ok=(np.ptp(y,axis=1)>0)&(cen>0)
        r2=np.full(len(y),np.nan);r2[ok]=1-(bias[ok]/cen[ok])**2
        m=(d>floor)&(z<=.02);r=r2>=.99
        out.update({q:z,q+'_norm':d,q+'_abs':bias,q+'_rmse':bias/np.sqrt(y.shape[1]),q+'_r2':r2,
            q+'_near':(d<=floor).astype(int),q+'_hit2':m.astype(int),q+'_hit99':r.astype(int),q+'_joint':(m&r).astype(int)})
        hits.append(m&r)
    out['E']=np.mean([out[q] for q in 'uNR'],axis=0);out['joint']=np.logical_and.reduce(hits).astype(int)
    return out
def byrow(header,keys,cols):
    return [dict(header,key=k,**{q:(v[i] if np.isfinite(v[i]) else '') for q,v in cols.items()}) for i,k in enumerate(keys)]
def pressure(y,p):
    # Rows are independent loads. Critical set defined by nominal FE values.
    ii=np.flatnonzero(y<0)
    ii=ii[np.argsort(y[ii],kind='stable')[:int(np.ceil(.1*len(ii)))]]
    if not len(ii):return ii,np.zeros(0),[np.nan]*5
    v=-y[ii];under=np.maximum(v-np.maximum(-p[ii],0),0.)
    return ii,under,[under.mean()/1e3,under.max()/1e3,under.mean()/v.max(),(under/v).mean(),norm((p-y)[ii])/np.sqrt(len(ii))/1e3]
def layer(x,ids,keys,Y,P,h,data=None,criticalfile=None):
    F=x['F'];f=x['free'];c=x['fixed']
    bf,bc,k,K=system(x) if data is None else data
    a=numeric(Y,P)
    U,N,R=from_u(x,F,P[0],bf,bc,k)
    a.update(resN=vrel((bf.T@P[1].T).T,F[:,f]),resU=vrel((K@U.T).T,F[:,f]),
        const=vrel(P[1],N,1e-6),react=vrel(P[2],R,1.),balance_R=vrel(P[2],(bc.T@P[1].T).T-F[:,c],1.))
    for label,V in [('fe',Y),('pr',P)]:
        Z=np.zeros_like(F);Z[:,f]=V[0];z=Z[:,2::3];w=np.abs(z);peak=w.max(1)
        ties=w>=peak[:,None]-np.maximum(1e-12,1e-8*peak)[:,None]
        uid=ids['node_ids'].astype('int64')
        pos=np.where(ties,uid[None,:],np.iinfo(np.int64).max).argmin(1)
        if label=='fe': truth=ties; i=pos;z0=z
        else:j=pos
        a[label+'_peak_mm']=peak*1e3;a[label+'_node']=uid[pos];a[label+'_ties']=ties.sum(1)
        for name,sgn in [('tension',1),('pressure',-1)]:
            idx=(sgn*V[1]).argmax(1)
            a[label+'_'+name+'_kN']=(sgn*V[1]).max(1)/1e3
            a[label+'_'+name+'_id']=ids['member_ids'].astype('int64')[idx]
    a.update(peak_hit=truth[np.arange(len(F)),j].astype(int),dist_m=norm(x['xyz_m'][i]-x['xyz_m'][j],axis=1),
            peak_bias_mm=a['pr_peak_mm']-a['fe_peak_mm'],at_true_mm=(z-z0)[np.arange(len(F)),i]*1e3)
    q=np.argsort(-np.abs(Y[1]),axis=1,kind='stable')[:,:int(np.ceil(.05*Y[1].shape[1]))]
    nv=np.take_along_axis(P[1]-Y[1],q,1)/1000
    a.update(top5_MAE_kN=abs(nv).mean(1),top5_bias_kN=nv.mean(1),top5_max_kN=abs(nv).max(1),
        top5_flip=(np.take_along_axis(P[1]*Y[1],q,1)<0).sum(1))
    crit=[];mids=ids['member_ids'].astype('int64')
    for n,key in enumerate(keys):
        ii,under,w=pressure(Y[1][n],P[1][n])
        crit.append([len(ii),*w,mids[ii[np.argmax(under)]] if len(ii) else np.nan])
        if criticalfile and len(ii):
            text=''.join(f"{h['tag']},{h['arm']},{h['seed']},{key},{mid},{ff:.12g},{pp:.12g},{dd:.12g}\n"
               for mid,ff,pp,dd in zip(mids[ii],Y[1][n,ii]/1e3,P[1][n,ii]/1e3,under/1e3))
            criticalfile.write(text)
    for k,v in zip(['p_count','B_kN','max_under_kN','B_over_max','B_over_bar','p_rmse_kN','max_under_id'],np.array(crit).T):a[k]=v
    return byrow(h,keys,a)
def reciprocity(x,P,h):
    F=x['F'][:30,x['free']].T;U=P[0][:30].T;sc=norm(F,axis=0)
    Q,s,Vt=np.linalg.svd(F/sc,full_matrices=False);keep=s>1e-10*s[0]
    H=Q[:,keep].T@((U/sc)@(Vt[keep].T/s[keep]))
    ev=np.linalg.eigvalsh((H+H.T)/2);neg=ev[0]/max(abs(ev));w=(F*U).sum(0)
    return dict(h,rank=int(keep.sum()),eta=norm(H-H.T)/norm(H),mineig_ratio=neg,negative=int(neg<-1e-9),
        nonpositive_loads=int((w<=0).sum()),counter_J=(F[:,1]-1.5*F[:,0])@(U[:,1]-1.5*U[:,0]))
def envelope(ids,Y,P,h,stream=None):
    # L is signed-direction regret. Lpos clips the selected FE magnitude to zero after sign reversal.
    mids=ids['member_ids'].astype('int64');n=np.arange(len(mids))
    for sign,key in [(1,'T'),(-1,'C')]:
        y=sign*Y[1][:30];p=sign*P[1][:30];truth=y.max(0);best=p.max(0)
        ok=truth>0; idx=n[ok];c=p.argmax(0);fc=y.argmax(0);at=y[c,n]
        hit=(at>=truth-np.maximum(1e-6,1e-8*abs(truth)))&(best>0)&ok
        L=(truth-at)/1000;Lp=(truth-np.maximum(at,0))/1000;b=(best-at)/1000
        gap=(best-truth)/1000
        assert min(L)>=0 and np.max(abs(gap-b+L))<1e-8
        if stream:
            text=''.join(f"{h['tag']},{h['arm']},{h['seed']},{key},{mids[i]},{fc[i]+1},{c[i]+1},{int(hit[i])},{truth[i]/1e3:.12g},{at[i]/1e3:.12g},{best[i]/1e3:.12g},{L[i]:.12g},{Lp[i]:.12g},{b[i]:.12g},{gap[i]:.12g}\n" for i in idx)
            stream.write(text)
        if not len(idx):continue
        i=idx[L[ok].argmax()];strong=truth>1e-6
        stats=dict(h,sign=key,count=len(idx),hits=int(hit.sum()),hit=hit[ok].mean(),no_same=int((best[ok]<=0).sum()),
            reverse=int((at[ok]<0).sum()),tiny=int((~strong&ok).sum()),mean_L=L[ok].mean(),p95_L=np.quantile(L[ok],.95),
            max_L=L[i],mean_Lpos=Lp[ok].mean(),p95_Lpos=np.quantile(Lp[ok],.95),max_Lpos=Lp[ok].max(),
            mean_bias=b[ok].mean(),mae_bias=abs(b[ok]).mean(),p95_absbias=np.quantile(abs(b[ok]),.95),mae_env=abs(gap[ok]).mean(),
            mean_loss_ratio=(L[strong]*1000/truth[strong]).mean(),p95_loss_ratio=np.quantile(L[strong]*1000/truth[strong],.95),
            worst_id=mids[i],worst_fe_key=f'C{fc[i]+1:02}',worst_pred_key=f'C{c[i]+1:02}',worst_true_kN=truth[i]/1e3,
            worst_at_kN=at[i]/1e3,worst_pred_kN=best[i]/1e3,worst_ratio=L[i]*1000/truth[i],worst_bias=b[i],worst_gap=gap[i])
        yield stats,L[ok]
def increments(keys,Y,P,h):
    assert keys[34:36]+keys[38:40]==['S350','S650','W200','W400']
    pairs=[(35,34,'dS'),(39,38,'dW'),(37,36,'dS_out'),(41,40,'dW_out'),(47,46,'dY_S'),(49,48,'dY_W'),
       (38,50,'add_W200'),(39,50,'add_W400'),(48,53,'add_Y6'),(49,53,'add_Y4')]
    delta=lambda V:[np.stack([v[i]-v[j] for i,j,_ in pairs]) for v in V]
    a=numeric(delta(Y),delta(P))
    for (i,j,k),r in zip(pairs,byrow(h,[v[2] for v in pairs],a)): yield dict(r,end=keys[i],start=keys[j])
    for j in range(4):
        d=np.array([relative(v[0]+.52*v[50+j],v[30+j],fl) for v,fl in zip(P,FLOOR)])
        yield dict(h,key='self_'+keys[50+j],u=d[0],N=d[1],R=d[2],E=d.mean())
def detail_file(path,mode):
    f=gzip.open(path,'wt',encoding='utf-8',newline='',compresslevel=2)
    f.write('tag,arm,seed,sign,member,fe_combo,pred_combo,hit,fe_peak_kN,fe_at_pred_kN,pred_peak_kN,L_kN,Lpos_kN,b_kN,gap_kN\n' if mode=='env' else 'tag,arm,seed,key,member,FE_N_kN,pred_N_kN,under_kN\n')
    return f
def run_score(out,source):
    out.mkdir(exist_ok=True,parents=True);samples=[];en=[];rec=[];inc=[];errors=[];pool=defaultdict(list);checks=[]
    with detail_file(out/'members.csv.gz','env') as f,detail_file(out/'critical.csv.gz','pressure') as g:
        for r in devbook():
            x,ids,keys,Y=devget(r);t=r['tag']; sys0=system(x);st=time.time()
            for arm,seed,P in source(t,x,Y):
                h=dict(meta(t),arm=arm,seed=seed)
                good=np.logical_and.reduce([np.isfinite(v).all(1) for v in P])
                if not good.all():
                    errors.extend(dict(h,key=keys[i],reason='nonfinite') for i in np.flatnonzero(~good))
                    table(out/'failures.csv',errors);raise ValueError('retained nonfinite cases, suspend comparison')
                s=layer(x,ids,keys,Y,P,h,sys0,g);samples.extend(s)
                rec.append(reciprocity(x,P,h));inc.extend(increments(keys,Y,P,h))
                for row,values in envelope(ids,Y,P,h,f):
                    en.append(row);pool[arm,seed,row['sign']].append(values)
            print(t,len(samples),round(time.time()-st,2),flush=True)
    table(out/'scores.csv',samples);table(out/'work.csv',rec);table(out/'envelope.csv',en);table(out/'deltas.csv',inc)
    table(out/'failures.csv',errors,keys=['tag','family','scale','cohort','arm','seed','key','reason'])
    summaries=[]
    for (arm,seed,sign),ls in pool.items():
        rs=[r for r in en if r['arm']==arm and r['seed']==seed and r['sign']==sign]
        a=np.concatenate(ls);worst=max(rs,key=lambda r:r['max_L'])
        z=dict(arm=arm,seed=seed,sign=sign,parents=len(ls),bars=len(a),pooled_mean=a.mean(),pooled_p95=np.quantile(a,.95),
            **{k:np.mean([r[k] for r in rs]) for k in ('mean_L','p95_L','mean_Lpos','p95_Lpos','mean_bias','mae_bias','mae_env','hit')},
            worst_tag=worst['tag'],**{k:v for k,v in worst.items() if k.startswith('worst_') or k=='max_L'})
        summaries.append(z)
    table(out/'pooled.csv',summaries)
    dump(out/'coverage.json',dict(parents=30,plans=len(samples),main=len(samples)//54*50,aux=len(samples)//54*4,
        failure_count=len(errors),env_rows=sum(int(r['count']) for r in en),valid_all=all(np.isfinite(r['E']) for r in samples)))
