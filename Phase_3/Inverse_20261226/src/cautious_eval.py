"""Join independent outcomes only after all lists and model updates are committed."""
from write_study import *
def ppv(a,c,e,p):
    return p*c/((1.-p)*a+p*(c+e))
def evaluate_gates():
    fixed=check_fixed()
    u=readj(A/'sealed.json')
    assert u['submit']==sha(A/'submitted.json')
    for f,z in [('truth',fixed),('actions',u)]:verify(A/f,'*.npz',z[f])
    lines=cuts()
    rows=[];directs=[];perf=[];seen=[];timer=time.time()
    hist=readt(OUT/'tables/held_loads.csv')
    for (f,g),nn in zip(each(),counts(test)):
        y=get(A/f'truth/{g}.npz');a=get(A/f'scores/{g}.npz');o=get(A/f'actions/{g}.npz')
        assert np.array_equal(o.token,y.token) and np.array_equal(o.token,a.token)
        for k,v in gate(a,lines[g]).items():assert np.array_equal(v,getattr(o,k))
        M=model(g)
        assert all(np.array_equal(v,q[:-1000]) for v,q in zip(roster(M,test,nn),(y.token,y.st,y.t,y.d)))
        H=y.st==1;D=y.st==2;L=y.st==3
        assert L.sum()==1000 and np.all(L[-1000:]) and H.sum()+D.sum()==sum(nn)
        s=validation(M)
        assert all(q['sha']==tag(s.F[:,int(q['load'])-1]) for q in hist if int(q['g'])==g)
        z=NS(y=y,o=o,D=D,H=H)
        res,_=scoregraph(M,s,z,np.zeros(len(D),bool),None)
        delta=res[:,1,:,0]-res[:,0,:,0]
        flip=(delta<-1.e-5).any(1)&(delta>1.e-5).any(1)
        hit=D&o.alarm&np.any(o.issued==y.t[:,None]+1,1)
        code=dict(family=f,g=g)
        seen.append(dict(**code,nh=int(H.sum()),nd=int(D.sum()),fa=int((o.alarm&H).sum()),hits3=int(hit.sum()),bias_alarm=int((L&o.alarm).sum()),bias_n=int(L.sum())))
        for h,act in [('none',np.zeros(len(D),bool)),('broad',o.write>0),('strict',o.strict),('p01',o.p01),('p001',o.p001)]:
            good=D&act&(o.write==y.t+1);bad=D&act&~good
            assert np.all(~good|hit)
            rows.append(dict(**code,method=h,nh=H.sum(),nd=D.sum(),n_bias=L.sum(),true_write=good.sum(),
                        wrong=bad.sum(),false_write=(H&act).sum(),bias_write=(L&act).sum(),
                        no_write=(D&~act).sum(),wrong_flip=(bad&flip).sum(),sum_error=abs(y.d[good]-o.dwrite[good]).sum()))
            rv=np.where(act[:,None,None],res[:,1],res[:,0])
            for key,mask in [('health',H),('damage',D)]:
                agg=rv[mask].sum(0)
                for i in range(3):
                    perf.append(dict(**code,method=h,state=key,n=mask.sum(),load=i+1,**{v:agg[i,k]/mask.sum() for k,v in enumerate(fields)}))
            if h=='p01':
                z1=NS(**vars(z));z1.o=NS(**{**vars(o),'strict':act})
                res[:,2]=rv
                directs+=direct(M,s,z1,res)
        print(f,g,len(directs),round(time.time()-timer,1),flush=True)
    tab(A/'base.csv',seen);tab(A/'by_graph.csv',rows);tab(A/'loads.csv',perf);tab(A/'direct.csv',directs)
    gross=[];precision=[];risk=[];tail=.05/24
    for h in ['none']+tags:
        b=[v for v in rows if v['method']==h]
        r={k:sum(v[k] for v in b) for k in list(b[0])[3:]}
        assert r['nh']==r['nd']==1200000 and r['n_bias']==40000
        assert r['true_write']+r['wrong']+r['no_write']==r['nd']
        info=dict(method=h,**r)
        if h!='none':
            for k,u,n in [('A','false_write','nh'),('B','true_write','nd'),('E','wrong','nd')]:
                info[k]=r[u]/r[n];info[k+'lo'],info[k+'hi']=cp(r[u],r[n],tail)
            info['mae']=r['sum_error']/r['true_write']
            for p in prob:
                v=ppv(info['A'],info['B'],info['E'],p)
                lo=ppv(info['Ahi'],info['Blo'],info['Ehi'],p)
                hi=ppv(info['Alo'],info['Bhi'],info['Elo'],p)
                assert lo<=v<=hi
                precision.append(dict(method=h,prevalence=p,ppv=v,lo=lo,hi=hi,
                    write_rate=p*(info['B']+info['E'])+(1.-p)*info['A']))
        gross.append(info)
        for j in range(4):
            def mix(name):
                selected=[t for t in perf if t['method']==h and t['state']==name and j in (0,t['load'])]
                assert sum(int(t['n']) for t in selected)==1200000*(3 if j==0 else 1)
                return np.average([[v[l] for l in fields] for v in selected],axis=0,weights=[v['n'] for v in selected])
            p0,p1=mix('health'),mix('damage')
            for p in [0]+prob:risk.append(dict(method=h,load=j,prevalence=p,**dict(zip(fields,p0*(1.-p)+p1*p))))
    tab(A/'totals.csv',gross);tab(A/'precision.csv',precision);tab(A/'risk.csv',risk)
    alarm={k:sum(v[k] for v in seen) for k in list(seen[0])[2:]}
    assert sum(v['bias_n'] for v in seen)==40000
    done=dict(sealed=sha(A/'sealed.json'),plan=sha(DIR/'plans/19.md'),outputs=frozen(A,'*.csv'),base=alarm,tail=tail,
              max_odds_err=max(float(t['err']) for t in readt(A/'quadrature.csv')),
              direct=len(directs),max_direct={k:max(v[k] for v in directs) for k in fields})
    dump(A/'done.json',done)
    print(alarm,done['max_direct'],done['max_odds_err'])
    for v in precision:
        if v['prevalence']==.01:print(v)

