"""Frozen B11-S direct heads. Totals per setting, then a single HL-LH contrast per seed."""
from plan14b import HERE,ROOT,D,SEEDS,FAC,Q,b,np,norm,inputs,locked,heads
from reference14b import fe_read,fe_path,design,LOCK,gzrows
from score03 import channels,valid_scores

def weights():
    bank = {}
    for r in heads():
        with np.load((D/r['weights']).resolve(),allow_pickle=False) as f:
            bank[int(r['seed'])] = [f['w'+str(i)][int(r['index0'])] for i in range(9)]
    return bank

def scalar(a):
    return {k:('' if k.endswith('_R2') and not np.isfinite(v[0]) else v[0].item())
            for k,v in a.items()}

def diagnostics(qs,ref,pred,ij):
    cols = {}
    for q,y,p in zip(qs,ref,pred):
        den = norm(y)*norm(p)
        cols[q+'_pred_norm'] = norm(p)
        cols[q+'_cos'] = (np.vdot(y,p)/den if den else '')
    for h,i in enumerate(ij,1):
        cols.update({f'FE_N{h}_N':ref[1][0,i],f'pred_N{h}_N':pred[1][0,i],
                     f'signed_N{h}_N':pred[1][0,i]-ref[1][0,i]})
    return cols

def analyze(r,W,cache):
    t = r['tag']
    x0,F,ids = inputs(t)
    ij = [r['row1_0'],r['row2_0']]
    info = {k:r[k] for k in ('tag','parent','family','scale','cohort','id1','id2','role','nominal_m2','E_Pa')}
    info.update(key='C06',phase='fixed',force_sha=r['force_C06'],Fc_N=r['Fc_N'],
                arm='B11',distribution='S',slots='H+',state='H',step=20000,index0=199)
    cases,changes,signed = [],[],[]
    path = HERE/'pred'/f'{t}.npz'
    arrays = dict(plan_sha=LOCK)
    sets = {}
    for label in FAC:
        x,k = design(x0,ij,label)
        assert b.sha(fe_path(t,label))==cache[t,label]
        Y,_ = fe_read(t,label,x,k,F,ids)
        G,L = b.graph(x),b.features(x,F)
        assert all(z.shape==(1,y.shape[1],16) for z,y in zip(L,Y))
        crit = np.argsort(-abs(Y[1]),axis=1,kind='stable')[:,:int(np.ceil(.05*len(k)))]
        P,base = {},{}
        sets[label] = (G,L,Y,P,base)
        for s in SEEDS:
            pred = b.prediction(x,G,F,W[s],features0=L)
            explicit = b.prediction(x,G,F,W[s],explicit=True)
            glob = b.prediction(x,G,F,W[s],local=False)
            P[s],base[s] = pred,glob
            assert all(y.shape==p.shape for y,p in zip(Y,pred))
            ok = all(np.isfinite(p).all() for p in pred)
            row = dict(**info,setting=label,seed=s,pair_id=f'{t}_{s}',valid=int(ok),
                       reason='' if ok else 'nonfinite',k_sha=b.digest(k),mean_k_N_m=k.mean(),
                       mean_EA_pair_N=(x['E_Pa']*x['area_m2'])[ij].mean(),max_abs_d=0.,
                       fe_file=fe_path(t,label).relative_to(ROOT).as_posix(),
                       pred_file=path.relative_to(ROOT).as_posix())
            for h,i in enumerate(ij,1):
                row.update({f'A{h}_m2':x['area_m2'][i],f'k{h}_N_m':k[i],f'ratio{h}':k[i]/k.mean()})
            for q,p in zip(Q,pred):
                arrays[f'{label}_{s}_{q}'] = p
            if ok:
                row['explicit_rel_max'] = max(b.check(u,v,'gate '+q,floor=eps)
                       for u,v,q,eps in zip(explicit,pred,Q,b.o.FLOOR))
                a,sign = valid_scores(x,ids,F,Y,pred,crit,np.array([True]))
                row.update(scalar(a))
                row.update(diagnostics(Q,Y,pred,ij))
                for i,err in zip(crit[0],sign[0]):
                    signed.append(dict(tag=t,setting=label,seed=s,member_id=ids['member_ids'][i],
                                  FE_N=Y[1][0,i],pred_N=pred[1][0,i],signed_N=err))
            cases.append(row)
    b.pack(path,**arrays)
    g1,l1,y1,p1,h1 = sets['LH']
    g2,l2,y2,p2,h2 = sets['HL']
    vis = dict(tag=t,global_max_abs=max(np.max(abs(g1[k]-g2[k])) for k in ('g','U','N','T','pool')),
               pool_code_max_abs=np.max(abs(b.o.code(g1,F)-b.o.code(g2,F))))
    for q,a,c in zip(Q,l1,l2):
        diff = c-a
        vis[q+'_local_rel'] = norm(diff)/norm(a)
        vis[q+'_cols_changed'] = np.count_nonzero(norm(diff[0],axis=0))
        vis[q+'_rows_changed'] = np.count_nonzero(norm(diff[0],axis=1))
    dy = [v-u for u,v in zip(y1,y2)]
    for s in SEEDS:
        dp = [v-u for u,v in zip(p1[s],p2[s])]
        ok = all(a['valid'] for a in cases if a['seed']==s)
        row = dict(**info,pair_id=f'{t}_{s}',seed=s,contrast='HL-LH',common=int(ok),
                   reason='' if ok else 'nonfinite',gate_max_abs=np.max(abs(b.gate(W[s],g1['g'])[0]-b.gate(W[s],g2['g'])[0])),
                   global_pred_max_abs=max(np.max(abs(a-c)) for a,c in zip(h1[s],h2[s])))
        if ok:
            row.update(scalar(channels(dy,dp)))
            row.update(diagnostics(Q,dy,dp,ij))
            for i,(q,floor) in enumerate(zip(Q,b.o.FLOOR)):
                row[q+'_FE_change_rel'] = norm(dy[i])/max(norm(y1[i]),floor)
                row[q+'_pred_change_rel'] = norm(dp[i])/max(norm(p1[s][i]),floor)
                row[q+'_amp_ratio'] = norm(dp[i])/norm(dy[i]) if norm(dy[i])>floor else ''
                row[q+'_same_prediction'] = int(np.array_equal(p1[s][i],p2[s][i]))
                # Local readout including graph gates must explain any difference beyond the global branch.
                def loc(l,g):
                    return l[i]@(W[s][6+i]*b.gate(W[s],g['g'])[0][0].prod(0))
                dl = loc(l2,g2)-loc(l1,g1)
                rem = dp[i]-(h2[s][i]-h1[s][i])-dl
                err = norm(rem)/max(norm(p1[s][i]),norm(p2[s][i]),floor)
                assert err<1e-12
                row[q+'_local_closure'] = err
        changes.append(row)
        for a in cases:
            if a['seed']!=s:
                continue
            a.update(common=int(ok),global_max_abs=vis['global_max_abs'])
            for q in Q:
                a[q+'_local_rel'] = vis[q+'_local_rel']
            if a['setting']=='HL' and ok:
                a.update({'delta_'+k:row[k] for k in list('uNRE')+
                            [q+u for q in Q for u in ('_norm','_pred_norm','_abs','_near','_cos')]})
    return cases,changes,vis,signed

if __name__=='__main__':
    assert b.sha(HERE/'plan.json')==LOCK
    roster = locked()
    W = weights()
    cache = {(r['tag'],r['setting']):r['sha256'] for r in b.rows(HERE/'mechanics.csv')}
    totals,delta,features,errors = [],[],[],[]
    for r in roster:
        cases,changes,vis,signed = analyze(r,W,cache)
        totals.extend(cases)
        delta.extend(changes)
        features.append(vis)
        errors.extend(signed)
    assert (len(totals),len(delta),len(features))==(54,27,9)
    b.table(ROOT/'section_swap.csv',totals)
    b.table(HERE/'deltas.csv',delta)
    b.table(HERE/'features.csv',features)
    gzrows('critical.csv.gz',errors)
    print('valid',sum(r['valid'] for r in totals),'common pairs',sum(r['common'] for r in delta))
    for rows in [totals,delta]:
        for s in [*SEEDS,None]:
            a = [r for r in rows if r.get('common') and (s is None or r['seed']==s)]
            print(s,len(a),[round(float(np.mean([r[q] for r in a]))*100,5) for q in 'uNRE'])
