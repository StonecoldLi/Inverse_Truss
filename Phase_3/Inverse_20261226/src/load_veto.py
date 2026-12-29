"""Independent test of a two-load consistency veto on selected candidates.
Submit sees nominal templates and released measurements, not truth for choosing actions.
Grade joins sealed decisions to states. Fixed protocol in plans/20.md.
"""
from write_study import *
F=OUT/'runs/load_veto'
designs=dict(nominal=(0.,0.),mild=(.0001,.0001),high=(.001,.001),opposite=(.001,-.001))
plan=dict(key=622,n=[0,5000,5000])
qmax=-2.*math.log(.001)
def basis(M,c,T):
    x=M.U[c.rows,:2].T/(math.sqrt(2)*c.sig)
    t=T.reshape(len(T),2,-1)
    size=np.linalg.norm(t,axis=2,keepdims=True)
    u=t/np.where(size>0,size,1.)
    b=x-u*np.einsum('mli,li->ml',u,x)[:,:,None]
    d=np.linalg.norm(b,axis=2,keepdims=True)
    available=d>np.linalg.norm(x,axis=1,keepdims=True)*1.e-9
    return x,np.where(available,b/np.where(d>0,d,1.),0.),available[:,:,0].sum(1)
def residual(Y,W,dim,lead):
    ids=(lead-1).clip(0)
    z=np.einsum('ijk,ijk->ij',Y.reshape(len(Y),2,-1),W[ids])
    return (z**2).sum(1),np.where(lead>0,dim[ids],0)
def verify_projection(g,tag0,idx,Y,lead,q,dim,controls):
    from load_check import check_load
    from inverse import Structure
    s,blank=controls
    out=[]
    for i in np.flatnonzero(lead>0)[:3]:
        rows=[dict(z,healthy=0.,current=Y[i,j]*np.sqrt(2.)*float(z['sd_frame'])) for j,z in enumerate(blank)]
        v=check_load(s,rows,lead[i])
        err=abs(v['Q']-q[i])
        assert err<.0001 and v['dimension']==dim[i] and v['compatible']==(dim[i]==2 and q[i]<=qmax),(g,err)
        out.append(dict(g=g,scenario=tag0,i=idx+i,lead=lead[i],cpu=v['Q'],bulk=q[i],error=err))
    return out
def submit():
    check_selection()
    assert sha(R/'cuts.csv')==readj(R/'seal.json')['cuts']
    F.mkdir(exist_ok=False)
    for s in ('truth','actions','scores'):(F/s).mkdir()
    dump(F/'fixed.json',dict(plan=plan,scenarios=designs,threshold=qmax,cut=sha(R/'cuts.csv'),selection=sha(R/'selected.json'),
        refs={v:sha(DIR/v) for v in ['plans/20.md','src/load_veto.py','src/bound_worker.py','src/write_study.py','src/bespoke.py','src/invert.py','toolkit/load_check.py']}))
    pc,cc=mp.Pipe();proc=mp.Process(target=entry,args=(cc,));proc.start();cc.close()
    sys.path.insert(0,str(DIR/'toolkit'))
    from inverse import Structure
    lines=cuts();diag=[];record=[];start=time.time()
    try:
        for fam,g in each():
            M=model(g)
            _,c,r=list(configs(M,g))[-1]
            T=template(M,c)
            assert tag(T)==readj(R/f'pilot/{g}.json')['source']
            mu,W,dims=basis(M,c,T)
            pc.send(('new',(T,M.rho,M.w)))
            msg=pc.recv()
            if msg!='ok':raise RuntimeError(msg)
            token,st,t,d=roster(M,plan,plan['n'])
            np.savez(F/f'truth/{g}.npz',token=token,st=st,t=t,d=d)
            controls=(Structure(readj(OUT/f'handoff/models/G{g}/model.json')),readt(OUT/f'handoff/individual/G{g}/C/readings_template.csv'))
            for name,change in designs.items():
                rg=rng(622,36,g);batches=[];digest=hashlib.sha256()
                for i in range(0,len(token),384):
                    sl=slice(i,min(i+384,len(token)))
                    shape=(sl.stop-sl.start,2,len(c.rows))
                    err=rg.standard_normal(shape)
                    delta=signal(M,c,t[sl],d[sl]).reshape(shape)
                    diff=err+delta+np.asarray(change)[None,:,None]*(mu+delta)
                    Y=diff.reshape(len(delta),-1)
                    digest.update(Y.tobytes())
                    pc.send(('block',(Y,False)))
                    vals,msg=pc.recv()
                    if isinstance(vals,str):raise RuntimeError(msg)
                    q,k=residual(Y,W,dims,vals['lead'])
                    if i==0:diag+=verify_projection(g,name,i,Y,vals['lead'],q,k,controls)
                    batches.append(dict(**vals,Q=q,dim=k))
                data={k:np.concatenate([z[k] for z in batches]) for k in batches[0]}
                assert all(len(z)==len(token) and np.isfinite(z).all() for z in data.values())
                np.savez(F/f'scores/{name}_{g}.npz',token=token,**data)
                record.append(dict(g=g,scenario=name,channels=len(c.rows)*2,raw=c.cost,measurements=digest.hexdigest(),weak_directions=np.sum(dims<2)))
            print(g,len(diag),round(time.time()-start,2),flush=True)
    finally:
        if proc.is_alive():pc.send(('exit',None))
        proc.join();pc.close()
    assert proc.exitcode==0 and len(diag)==480
    tab(F/'examples.csv',diag);tab(F/'inputs.csv',record)
    dump(F/'submitted.json',dict(fixed=sha(F/'fixed.json'),**{k:frozen(F/k,'*.npz') for k in ('truth','scores')}))
def checked():
    spec=readj(F/'fixed.json');z=readj(F/'submitted.json')
    assert z['fixed']==sha(F/'fixed.json') and spec['cut']==sha(R/'cuts.csv') and spec['selection']==sha(R/'selected.json')
    for k,h in spec['refs'].items():assert sha(DIR/k)==h
    verify(F/'scores','*.npz',z['scores'])
    return z
def decide(a,line):
    v=gate(a,line)
    test=(a.Q<=qmax)&(a.dim==2)
    return dict(**v,compatible=test,strict_Q=v['strict']&test,p01_Q=v['p01']&test)
def issue():
    checked();lines=cuts()
    assert not any((F/'actions').glob('*.npz'))
    for fam,g in each():
        for name in designs:
            s=f'{name}_{g}.npz'
            a=get(F/'scores'/s)
            np.savez(F/'actions'/s,**decide(a,lines[g]))
    dump(F/'sealed.json',dict(submission=sha(F/'submitted.json'),actions=frozen(F/'actions','*.npz')))
    print('complete',len(list((F/'actions').glob('*.npz'))))
def grade():
    z=checked();u=readj(F/'sealed.json')
    assert u['submission']==sha(F/'submitted.json')
    verify(F/'truth','*.npz',z['truth'])
    verify(F/'actions','*.npz',u['actions'])
    lines=cuts();rows=[];checks=[]
    for fam,g in each():
        y=get(F/f'truth/{g}.npz')
        M=model(g)
        assert all(np.array_equal(v,b) for v,b in zip(roster(M,plan,plan['n']),(y.token,y.st,y.t,y.d)))
        H=y.st==1;D=y.st==2
        _,c,r=list(configs(M,g))[-1]
        mu,W,dim=basis(M,c,template(M,c))
        rg=rng(622,36,g)
        # Check Q at the true damaged member only after the actions are sealed.
        Y=rg.standard_normal((len(H),2*len(c.rows)))+signal(M,c,y.t,y.d)
        assert tag(Y)==next(v['measurements'] for v in readt(F/'inputs.csv') if v['g']==str(g) and v['scenario']=='nominal')
        q,dims=residual(Y[D],W,dim,y.t[D]+1)
        checks.append(dict(g=g,n=len(q),Qsum=q.sum(),missing=(dims!=2).sum(),over=(q>qmax).sum()))
        for name in designs:
            s=f'{name}_{g}.npz'
            a=get(F/'scores'/s);o=get(F/'actions'/s)
            assert np.array_equal(o.token,y.token)
            for k,v in decide(a,lines[g]).items():assert np.array_equal(v,getattr(o,k))
            hit=D&o.alarm&(o.issued==y.t[:,None]+1).any(1)
            for key in ('strict','strict_Q','p01','p01_Q'):
                act=getattr(o,key)
                right=D&act&(o.write==y.t+1)
                wrong=D&act&~right
                no_dim=(a.dim!=2)&getattr(o,key.split('_')[0])
                if name=='nominal' and key.endswith('_Q'):
                    lost=D&~act&getattr(o,key.split('_')[0])&(o.write==y.t+1)
                    assert lost.sum()<=np.sum((dims!=2)|(q>qmax))
                rows.append(dict(family=fam,g=g,scenario=name,method=key,nh=H.sum(),nd=D.sum(),
                  fa=(H&o.alarm).sum(),hits3=hit.sum(),false_write=(H&act).sum(),correct=right.sum(),
                  wrong=wrong.sum(),no_write=(D&~act).sum(),missing_dim=no_dim.sum()))
    summary=[]
    for fam in ['all',*orig]:
        for name in designs:
            for key in ('strict','strict_Q','p01','p01_Q'):
                b=[v for v in rows if (fam=='all' or v['family']==fam) and v['scenario']==name and v['method']==key]
                d={k:sum(q[k] for q in b) for k in list(b[0])[4:]}
                assert d['correct']+d['wrong']+d['no_write']==d['nd']
                summary.append(dict(family=fam,scenario=name,method=key,**d))
    tab(F/'by_graph.csv',rows);tab(F/'summary.csv',summary);tab(F/'diagnostic.csv',checks)
    out=dict(seal=sha(F/'sealed.json'),outputs=frozen(F,'*.csv'),examples=len(readt(F/'examples.csv')),
             max_err=max(float(v['error']) for v in readt(F/'examples.csv')),truth={k:sum(v[k] for v in checks) for k in list(checks[0])[1:]})
    dump(F/'done.json',out)
    print(out['truth'],out['max_err'])
if __name__=='__main__':globals()[sys.argv[1]]()

