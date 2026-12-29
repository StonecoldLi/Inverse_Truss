"""F: no observed response, no stochastic selection, no parameter estimation.
Use the geometry rank test on every structure. Check local solutions, quantify
when the given stations miss the displacement entirely, and compare placements.
"""
from bridge import *
from endpoint import modes
from stations import top

def verify(g,x,m):
    y,sy=exact(x,return_lu=True);n=len(x['xyz_m'])
    B,C,k,K,lu=sy
    F=x['F']
    w=np.zeros((n*3,len(m.bars)))
    for i in range(3):w[3*m.nodes+i,np.arange(len(m.bars))]=m.h[:,i]
    w=w[x['free']]
    be=B@w
    be[m.bars,np.arange(len(m.bars))]-=1.
    V=lu.solve(np.asfortranarray(B[m.bars].T.toarray()))
    diff=V*k[m.bars]-w
    N,du,J=m.fixed(F,.1)
    D=m.assemble(du,n)[:,x['free']]
    tau=np.full(len(m.bars),.1)
    delta,dam,sy2=refactor_change(x,F,B,C,k,y,m.bars,tau)
    kd,Kd,lu2=sy2
    deriv_err=0.
    for j in range(len(F)):
        gj=lu2.solve(np.asfortranarray(B[m.bars].T.toarray()*(dam[1][j,m.bars]/(1-tau))))
        zj=np.zeros((len(m.bars),3*n))
        for i in range(3):zj[np.arange(len(m.bars)),3*m.nodes+i]=J[j,:,i]
        deriv_err=max(deriv_err,float(abs(gj-zj[:,x['free']].T).max()))
    obs=stations(x,g)
    check=dict(**context(g),be_err=abs(be).max(),h_err=abs(diff).max(),
        force_err_N=abs(N-y[1][:,m.bars]).max(),derivative_err_m=deriv_err,
        u_err_m=abs(D-delta[0]).max(),N_err_N=abs(delta[1]).max(),R_err_N=abs(delta[2]).max(),
        remote_ratio=(norm(diff,axis=0)/norm(w,axis=0)).max(),max_j=abs((B[m.bars]@V).diagonal()*k[m.bars]-1).max())
    assert check['force_err_N']<1.e-5 and check['h_err']<1.e-8 and check['be_err']<1.e-12
    assert check['u_err_m']<1.e-12 and check['N_err_N']<1.e-6 and check['R_err_N']<1.e-6 and deriv_err<1e-11
    return check,y,sy

def candidates(x,nodes):
    q=np.zeros(len(x['xyz_m']),bool);q[nodes]=True
    return np.flatnonzero(q[x['free']//3])

def allocation(y,sy,x,g,m,orig):
    # Matrix L[b,i] is the squared norm of K^-1 b_b observed at node i.
    # The sensitivity score below uses only unloaded influence columns. Magnitude
    # of the current force is a common multiplier of all locations for a given bar.
    B,C,k,K,lu=sy;n=len(k)
    req=set(map(int,m.nodes));old=set(map(int,orig))
    assert len(req)<=len(old) and not req-set(x['rank_R'])
    allnodes=np.array(sorted(req|old));a=len(allnodes)
    for node in allnodes:assert all(f in x['free'] for f in 3*node+np.arange(3))
    p=np.full(x['xyz_m'].size,-1,dtype=int);p[x['free']]=np.arange(len(x['free']))
    o=p[3*allnodes[:,None]+np.arange(3)]
    L=np.empty((a,n));mx=np.zeros(n);rho=np.zeros(n)
    pos=top(x)[0]
    t0=clock()
    for start in range(0,n,32):
        j=np.arange(start,min(n,start+32))
        v=lu.solve(np.asfortranarray(B[j].T.toarray()))
        rho[j]=k[j]*(B[j]@v).diagonal()
        mx[j]=abs(v[pos]).max(axis=0)
        L[:,j]=np.sum(v[o]**2,axis=1)
    t1=clock()
    # use exact result for single-node modes so impossible signals never
    # influence the choice between weakly coupled stations
    index={i:h for h,i in enumerate(allnodes)}
    from_formula=np.zeros((len(allnodes),len(m.bars)))
    from_formula[[index[j] for j in m.nodes],np.arange(len(m.bars))]=(norm(m.h,axis=1)/m.k)**2
    raw_diff=abs(np.sqrt(L[:,m.bars])-np.sqrt(from_formula)).max()
    L[:,m.bars]=from_formula
    # A. Prioritize indispensable nodes, then fill with original order.
    first=list(dict.fromkeys(list(sorted(req))+list(map(int,orig))))[:len(old)]
    # B. Add the missing nodes without removing old ones.
    # C. Starting from B, delete one nonessential sensor at a time. Maximize
    # sum log(captured influence energy + 1e-12 of initial), equal bar weights.
    remove=np.array([q for q,i in enumerate(allnodes) if i not in req],int)
    loss=[];kept=set(allnodes)
    den=L.sum(0)
    active=den>0
    assert active.all()
    for step in range(a-len(old)):
        li=-np.log1p(-L[remove]/(den*(1+1.e-12))).sum(1)
        j=li.argmin();p0=remove[j];k0=allnodes[p0]
        loss.append(dict(g=g,rank=step+1,removed=int(x['node_ids'][k0]),logloss=li[j]))
        kept.remove(k0)
        remove=np.delete(remove,j)
        den=L[[index[i] for i in sorted(kept)]].sum(0)
    t2=clock()
    sets=dict(old=old,priority=set(first),add=set(allnodes),greedy=kept)
    assert len(old)==len(kept)==len(first) and req<=set(first) and req<=kept
    signal={}
    for name,seq in sets.items():
        r=norm(y[1],axis=0)
        q=np.sqrt(L[[index[i] for i in sorted(seq)]].sum(0))
        signal[name]={'pair':q*r*1e6,'best':q*mx*k*1e9}
    rows=[]
    for j,node in enumerate(allnodes):
        rows.append(dict(g=g,node=int(x['node_ids'][node]),local=int(node in req),**{k:int(node in s) for k,s in sets.items()}))
    info=dict(used0=len(old),missing=len(req-old),same_greedy=len(kept&old),same_priority=len(set(first)&old),
              channel_count=3*len(old),extra=3*(a-len(old)),L_check=raw_diff,
              eval_columns_s=t1-t0,placement_s=t2-t1)
    return signal,rho,rows,loss,info

def run(out,keys):
    assert_fresh(out);t=clock()
    inventory=[];sample=[];ver=[];removed=[];places=[];ws=[];comp=[]
    index=group(read(RES/'signals/members.csv'),'g')
    for g in keys:
        x=bridge(g);m=modes(x);o=x['rank_R'][:int(BR[g]['p35'])]
        n=len(x['member_ids']);a=len(m.bars)
        miss=~np.isin(m.nodes,o);agree=m.both
        info=dict(**context(g),bars=n,stations=len(o),local=a,unique_nodes=len(set(m.nodes)),
                  missing_members=int(miss.sum()),missing_strict=int(sum(miss&agree)),
                  both=int(agree.sum()),geometric_only=len(m.geometry_only),component_only=len(m.direction_only))
        inventory.append(info)
        print(g,len(o),a,info['both'],info['missing_members'],round(clock()-t,2),flush=True)
        if a==0:continue
        check,y,sy=verify(g,x,m)
        N,du,J=m.fixed(x['F'],.10)
        assert len(y[0])==2
        for j,i in enumerate(m.bars):
            row=dict(g=g,bar=int(x['member_ids'][i]),role=x['member_role'][i],node=int(x['node_ids'][m.nodes[j]]),
                     in_set=int(not miss[j]),also_normalized=int(agree[j]),k_N_m=m.k[j],first_N=N[0,j],second_N=N[1,j])
            for l,v in enumerate('XYZ'):
                row['h'+v]=m.h[j,l]
                for z in range(2):row['u'+str(z+1)+v+'_um']=du[z,j,l]*1e6
            sample.append(row)
        s,rho,rows,loss,h=allocation(y,sy,x,g,m,o)
        check.update(h)
        places.extend(rows);removed.extend(loss);ver.append(check)
        direct=read(RES/'station/models'/(g+'_ref.csv'))
        assert [int(r['member']) for r in direct]==list(x['member_ids'])==[int(r['member']) for r in index[g,]]
        base={'pair':col(index[g,],'p35_XYZ_2'),'best':col(direct,'best0_um')}
        b=np.zeros(n,dtype=bool);b[m.bars]=1
        for k in base:
            err=abs(s['old'][k]-base[k])
            assert max(err)<1.e-7
            check['match_'+k]=max(err)
        for j in range(n):
            ws.append(dict(g=g,bar=int(x['member_ids'][j]),local=int(b[j]),rho=rho[j],
              pair_raw=base['pair'][j],best_raw=base['best'][j],
              **{key+'_'+kind:v[j] for key,dic in s.items() for kind,v in dic.items()}))
        for d in LEVELS:
            coef=d/(1-rho*d);noise=NOISE*1.e6
            for kind in base:
                before=base[kind]*coef
                for way,sig in s.items():
                    A=sig[kind]*coef
                    rec=dict(g=g,d=d,scenario=kind,layout=way,bars=n,
                      stations=len(o)+(h['missing'] if way=='add' else 0),old_stations=len(o),
                      old_weak=sum(before<noise),weak=sum(A<noise),old_tiny=sum(before<1.e-10),tiny=sum(A<1.e-10),
                      improved=sum((A>=noise)&(before<noise)),new_weak=sum((A<noise)&(before>=noise)),
                      improved_local=sum(b&(A>=noise)&(before<noise)),weak_local=sum(b&(A<noise)),
                      p50_um=np.median(A),p10_um=np.quantile(A,.1),min_um=np.min(A),old_p50_um=np.median(before))
                    comp.append(rec)
    table(out/'structures.csv',inventory)
    table(out/'changes.csv',sample);table(out/'checks.csv',ver)
    table(out/'placements.csv',places);table(out/'deletion.csv',removed)
    table(out/'responses.csv',ws);table(out/'compare.csv',comp)
    provenance(out/'environment.json',[__file__,ENGINE/'endpoint.py',BRIDGE/'index.csv'])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--models',nargs='+')
    opt=a.parse_args()
    run(opt.out,opt.models or BR)

