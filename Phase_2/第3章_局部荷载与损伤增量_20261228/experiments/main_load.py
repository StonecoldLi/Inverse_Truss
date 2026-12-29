"""Held-out load shapes on pre-existing development structures. Train and select first."""
from common import *
from graph_filter import GraphFilter,load_bank,cycles
from measures import envelope
from dual import archival
def label(j,k):
    if j<30:return 'regular'
    if j<34:return 'coeff'
    if j<42:return 'interp' if j in (34,35,38,39) else 'extrap'
    if j<44:return 'patch'
    if j<46:return 'point'
    if j<50:return 'sideY'
    if j<54:return 'plainWind'
    if j<66:return k[:-1]
    if j<78:return 'total'
    if j<86:return 'basic'
    return 'delta'
def error_fields(op,Y,P,F):
    pr=numeric(Y,P)
    key=('E','u','N','R','joint','u_r2','N_r2','R_r2')
    out={k:pr[k] for k in key}
    r=op.residual(P,F)
    N=P[1];ref=Y[1];m=abs(ref).max(axis=1)
    t=ref.argmin(axis=1)
    out['max_N_abs_N']=abs(N-ref).max(axis=1)
    out['rho_residual']=norm(r,axis=1)/np.maximum(1e-6,norm(F[:,op.f],axis=1))
    out['direct_equil']=vrel((op.B.T@N.T).T,F[:,op.f],1.e-6)
    out['Nconst']=vrel(N,(op.B@P[0].T).T*op.k,1.e-6)
    out['Eenergy']=np.sqrt(np.maximum(0,np.sum(((P[1]-ref)**2)/op.k,axis=1)/np.sum((ref**2)/op.k,axis=1)))
    out['peakN_abs_rel']=abs(abs(N).max(1)-m)/m
    out['maxN_over_magnitude']=out['max_N_abs_N']/m
    out['worst_pressure_under_N']=np.maximum(0,-ref-np.maximum(0,-N)).max(1)
    out['B_kN']=np.array([pressure(h,p)[2][0] for h,p in zip(ref,N)])
    return out
def methods(x,F,op,selection,coefs,refbase,models,allsteps):
    yield 'Aug',0,op.predict(F)
    for s,model in models.items():
        P=solve(dict(x,F=F),'gnn',model)
        yield 'GNN',s,P
        yield 'AGNN',s,op.extra_one(F,P[0])
    yield 'A1',0,op.extra_one(F,None)
    yield 'NoCoarse',0,GraphFilter(x,'none',op.sy).predict(F,coefs['none'])
    yield 'Cheb',0,op.predict(F,coefs['cheb'])
    for i,p in cycles(op,F,coefs['main'],counts=(1,2,4)):yield ('F24' if i==1 else f'F24x{i}'),0,p
    yield 'F48',0,op.predict(F,coefs['higher'])
    for i,p in op.pcg(F,[24,48,96]):yield 'CG'+str(i),0,p
def inputs(t,complexdir):
    x=get(t);r=next(r for r in read(complexdir/'index.csv') if r['tag']==t)
    xtra=load(complexdir/(t+'.npz'),r['sha'])
    v=xtra['F'];newkeys=list(xtra['keys'])
    labels=list(x['keys'])+newkeys+['C06+'+k for k in newkeys]+['b'+str(i) for i in range(8)]
    assert len(labels)==86
    F=np.vstack([x['F'],v,x['F'][5]+v,x['base8']])
    return x,F,labels
def run(out,fit,select,spec,complexdir,smoke=False):
    assert_fresh(out);start=clock()
    sel=jread(select)
    assert sel['selection']==ID and sel['n']==24 and sel['fit_sha']==sha(fit)
    bank=load_bank(fit)
    ct=dict(main=bank[sel['n']],higher=bank[48],none=load_bank(fit,'none')[24],cheb=np.array(jread(spec)['weights']))
    nets={s:weights('gnn',s) for s in SEEDS}
    case=parse(INPUT/'dev_C1_S5_02.json');C=case.C
    rows=[];en=[];tests=[];cross=[];mism=[];checks=[]
    for j,t in enumerate(TAGS if not smoke else [ID[0],LARGE[-1]]):
        x,F,labels=inputs(t,complexdir)
        z=dict(x,F=F)
        Y,sy=exact(z,return_lu=True)
        a=archival(z,x['base8'],C)
        ma=max(relative(i,o) for i,o in zip(a,Y))
        assert ma<1.e-9
        Y=a
        op=GraphFilter(x,'Aug',sy[:4])
        true=subset(Y,slice(54,66))
        assert max(relative(y[66:78]-y[5],y[54:66]) for y in Y)<1.e-8
        for m,s,P in methods(x,F,op,sel,ct,Y,nets,False):
            base=dict(**meta(t),arm=m,seed=s)
            delta=[q[66:78]-q[5] for q in P]
            active=[q[54:66] for q in P]
            basic=combine(C,subset(P,slice(78,86)))
            data=error_fields(op,Y,P,F)
            DD=error_fields(op,true,delta,F[54:66])
            for i,label0 in enumerate(labels):
                rows.append(dict(base,slot=i,key=label0,group=label(i,label0),**{k:v[i] for k,v in data.items()}))
            for i in range(12):
                rows.append(dict(base,slot=i+86,key=labels[54+i],group='delta',**{k:v[i] for k,v in DD.items()}))
            for entry,L in envelope(x,Y,P,base):
                en.append(entry)
            # Test response linearity separately from accuracy. Forces at constrained DOFs are included.
            E1=numeric(subset(Y,slice(30)),basic)
            tests.append(dict(base,rank=op.dim,exact_reassembly=ma,regular_via_basis=E1['E'].mean(),regular_via_hits=E1['joint'].sum(),
                     power_symmetry=relative((F[:30,op.f]@P[0][:30].T).T,F[:30,op.f]@P[0][:30].T),
                     **{q+'_delta_difference':float(norm(b-a)/max(norm(r),1.e-12)) for a,b,r,q in zip(active,delta,true,'uNR')},
                     **{q+'_regular_superposition':float(norm(a[:30]-b)/max(norm(y[:30]),1.e-12)) for a,b,y,q in zip(P,basic,Y,'uNR')}))
            if m in ('Aug','F24','F24x2','F24x4','F48','CG24','CG48'):
                for sig,key in [(1,'T'),(-1,'C')]:
                    f=sig*Y[1][:30];p=sig*P[1][:30]
                    g=f.max(0);q=p.max(0);j1=f.argmax(0);j2=p.argmax(0);at=f[j2,np.arange(len(g))]
                    bad=(g>0)&((q<=0)|(at<g-np.maximum(1e-6,1.e-8*abs(g))))
                    for i in np.flatnonzero(bad):
                        mism.append(dict(base,sense=key,member=x['member_ids'][i],truth=labels[j1[i]],pick=labels[j2[i]],best_N=g[i],
                                        chosen_FE_N=at[i],pred_N=q[i],loss_N=g[i]-at[i],no_sign=int(q[i]<=0)))
            if m in ('Aug','F24','F24x2','F24x4','F48','CG24'):
                # Store the complete envelope built from eight basic responses for completeness.
                for entry,L in envelope(x,Y,basic,base):cross.append(entry)
        print(j+1,t,'elapsed',round(clock()-start,1),flush=True)
    for k,v in [('scores',rows),('envelope',en),('linearity',tests),('recombined',cross),('misses',mism)]:
        table(out/(k+'.csv'),v)
    assert len(rows)==(2 if smoke else 30)*98*17
    provenance(out/'environment.json',[__file__,ENGINE/'graph_filter.py',fit,select,spec,complexdir/'index.csv'])
    print('Complete',len(rows),'rows',clock()-start)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fit',type=Path,default=RES/'fit/filters.json')
    p.add_argument('--select',type=Path,default=RES/'selection/selected.json')
    p.add_argument('--spec',type=Path,default=RES/'spectrum/chebyshev.json')
    p.add_argument('--complex',type=Path,default=INPUT/'complex')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    run(a.out,a.fit,a.select,a.spec,a.complex,a.smoke)
