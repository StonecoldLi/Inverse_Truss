"""O continuation. Reuse I's placements without retraining, check the consequences for
full fields and for the same sensor/bars transfer subspace via independent enclosures.
"""
from joint_cases import *
from output_space import right,correct,projected
from transfer_certificate import TransferAudit
from pressure_test import original,target
local_only='mix_avg_convex'
controls={'standard':'fixed2_0',original:'trained2_0'}
methods=['standard',original,local_only,target]
kindlist=['point','pair','patch','scattered']
def tests(case,lib,details):
    rows=[];record=details
    for kind,mode,args in case:
        a0=lib.batch(*args,jacobian=True)
        for j in range(len(a0[0])):
            raw=[v[j] for v in a0]
            u,d,up,jac=record[len(rows)]
            t0=u.compare(raw[0]);td=d.compare(raw[1]);tp=up.compare(raw[2])
            active=d.strong(u)
            ad=[h.strong(u,10000) for h in jac]
            check=[h.compare(z,step=10000) for h,z in zip(jac,raw[3].T)]
            live=[s for s,m in zip(check,ad) if m>0]
            state=''.join('?' if m==0 else 'w' if m<0 else '+' if v[1]==1 else '-' if v[1]<0 else '?' for m,v in zip(ad,check))
            assert len(state)==len(ad)==12
            rows.append(dict(kind=kind,mode=mode,row=j+1,before=t0[0],delta=td[0],after=tp[0],active=active,rel=td[1],Jactive=len(live),
                 Jpass=state.count('+'),Jfail=state.count('-'),Jopen=sum(v[1]==0 for v in live),
                 Jweak=state.count('w'),Junknown=ad.count(0),Jabs=int(all(v[0]==1 for v in check)),
                 Jabs_undecided=sum(v[0]==0 for v in check),J_by_candidate=state,
                 initial_high_m=t0[2],delta_high_m=td[2],after_high_m=tp[2],rel_high=td[3],
                 Jstep_high_m=max(v[2] for v in check),Jrel_high=max((v[3] for v in live if v[3] is not None),default=0.)))
    assert len(rows)==384
    return rows
def sensor(g,x,I,S,sy,op,test,coeff):
    case=list(design(g,x));F=x['F']
    auditor=TransferAudit(x,I,S,F,WEIGHT)
    targets=[]
    for kind,mode,(node,f,idx,d,c,w) in case:
        for j in range(len(node)):
            targets.append(auditor.evaluate(node[j],f[j],idx[j],d[j],None if c is None else c[j],None if w is None else w[j]))
    assert len(targets)==384
    W=right(sy,I,S);scores=[];models=[]
    for k in methods:
        Y=next(correct(x,op,W,coeff[k]['weights'],(2,)))[1]
        col,rank,err=projected(sy,W,Y)
        lib=JointResponse(x,(*sy[:4],None),I,S,F,WEIGHT,columns=col)
        r=tests(case,lib,targets)
        if test is not None and k in controls:
            recorded=[v for v in test if v['arm']==controls[k]]
            assert len(r)==len(recorded)
            for i,(row,z) in enumerate(zip(r,recorded)):
                for col0,b in row.items():
                    assert str(b)==z[col0],(g,k,i,col0,b,z[col0])
        for row in r:scores.append(dict(g=g,arm=k,**row))
        models.append(dict(g=g,arm=k,rank=rank,ortho=err,cross=384 if k in controls and test is not None else 0))
    return scores,models
def full(g,x,sy,op,coeff):
    cols=[]
    for kind,mode,(node,f,*tail) in design(g,x):
        if mode!='pure':continue
        z=np.zeros((len(f),*x['xyz_m'].shape))
        z[np.arange(len(f))[:,None],node]=f
        assert norm(z,axis=2).sum(1).min()>999.9999999
        cols.append(z.reshape(len(f),-1))
    F=np.vstack(cols);assert len(F)==128
    Y=exact(x,F)
    rows=[];env=[]
    for a in methods:
        for step,R in cycles(op,F,coeff[a]['weights'],(1,2)):
            info=dict(g=g,model=BR[g]['tag'],arm=a,step=step)
            score=numeric(Y,R)
            e=norm((R[1]-Y[1])/np.sqrt(op.k),axis=1)/norm(Y[1]/np.sqrt(op.k),axis=1)
            assert max(e)<.005**step+1.e-10
            for j in range(len(F)):
                z,down,w=pressure(Y[1][j],R[1][j]);assert len(z)
                up=np.maximum(-R[1][j,z]+Y[1][j,z],0.)
                signed=Y[1][j,z]-R[1][j,z]
                rows.append(dict(**info,kind=kindlist[j//32],row=j%32+1,energy=e[j],
                     **{k:score[k][j] for k in ('E','u','N','R','joint','u_r2','N_r2','R_r2')},
                     count=len(z),under_N=down.mean(),over_N=up.mean(),peak_under_N=down.max(),mae_N=abs(signed).mean()))
            for kind,seq in zip(kindlist+['combined'],[np.arange(i,i+32) for i in (0,32,64,96)]+[np.arange(128)]):
                for mode,sg in [('T',1),('C',-1)]:
                    y=sg*Y[1][seq];p=sg*R[1][seq];pick=p.argmax(0);best=y.max(0);keep=best>0
                    gaps=best-y[pick,np.arange(len(best))]
                    wrong=keep&((p.max(0)<=0)|(gaps>np.maximum(1.e-6,abs(best)*1.e-8)))
                    worst=int(np.flatnonzero(keep)[np.argmax(gaps[keep])])
                    i0=seq[y[:,worst].argmax()];i1=seq[pick[worst]]
                    env.append(dict(**info,kind=kind,sign=mode,count=int(sum(keep)),wrong=int(sum(wrong)),meanloss_N=gaps[keep].mean(),
                         maxloss_N=gaps[worst],member=int(x['member_ids'][worst]),
                         fe_case=kindlist[i0//32]+str(i0%32+1),predicted_case=kindlist[i1//32]+str(i1%32+1),
                         actual_N=best[worst],at_selected_N=best[worst]-gaps[worst],bias_N=p[pick[worst],worst]-y[pick[worst],worst]))
    return rows,env
def run(out,models,check):
    assert_fresh(out)
    path=RES/'pressure_fit/coefficients.json'
    config=jread(path)
    assert all(config[k]['bern_peak']<.005 for k in methods)
    begin=clock()
    for g in models:
        x=bridge(g)
        S=stations(x,g,35,'Z')[:8];I=members(x,g)[0]
        sys0=system(x)
        op,h=prepare(x,.04,True,sys0)
        a,b=full(g,x,sys0,op,config)
        assert len(a)==1024 and len(b)==80
        table(out/'fields'/(g+'.csv'),a);table(out/'envelopes'/(g+'.csv'),b)
        tests0=read(check/'models'/(g+'.csv')) if check else None
        l,d=sensor(g,x,I,S,sys0,op,tests0,config)
        table(out/'stations'/(g+'.csv'),l);table(out/'models'/(g+'.csv'),d)
        print(g,len(l),round(clock()-begin,2),flush=True)
    provenance(out/'environment.json',[__file__,path,ENGINE/'transfer_certificate.py',ENGINE/'output_space.py',ENGINE/'joint_load.py',
        ENGINE/'graph_filter.py',Path(__file__).with_name('joint_cases.py')])
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--out',required=True,type=Path)
    c.add_argument('--models',nargs='+')
    c.add_argument('--compare',type=Path,default=RES/'transfer_audit')
    c.add_argument('--skip-check',action='store_true')
    a=c.parse_args()
    run(a.out,a.models or base,None if a.skip_check else a.compare)

