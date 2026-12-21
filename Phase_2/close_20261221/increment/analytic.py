"""Check finite increments and first-order linearization using only archived dev nominations."""
from mapdl_check import *
from statistics import median
rows=[]; ids=set()
for t in dev.tags:
    x=dev.inputs(t);y=dev.targets(t);L,B=geom(x)
    f=x['free'];bf=B[:,f]
    m=model(x,'H',-1,0.)
    _,lu=solve(m,B,L,getF(x,'C06'))
    for role in '123':
        r=dev.items[t]['states']['M'+role]
        g=dev.items[t]['states']['G'+role]
        assert r['members']==g['members'] and r['d']==g['d']
        d=r['d'];mid=r['members'][0];i,=np.where(x['member_ids']==mid)[0]
        ids.add((t,mid))
        b=bf[i,:].toarray().ravel()
        k=m['E'][i]*m['A'][i]/L[i];v=lu.solve(b)
        rho=float(k*b@v)
        assert 0<=rho<=1+1e-10
        for key,w in suffix.items():
            U=[y[s+w+'_u'] for s in ('H','M'+role,'G'+role)]
            N=y['H'+w+'_N'][i]
            assert abs(k*(b@U[0])-N)<1e-5
            dF=(x['G'+role+w+'_F']-x['H'+w+'_F']).ravel()
            assert max(abs(dF-(force(x,model(x,'G',i,d),i,d,key)-getF(x,key))))<1e-8
            tangent=v*(d*N)
            exact=tangent/(1-d*rho)
            dl=lu.solve(dF[f]);extra=dl+v*(d*k*(b@dl)/(1-d*rho))
            dm=U[1]-U[0]; dg=U[2]-U[0]; dw=U[2]-U[1]
            absE=norm(dm-exact);absG=norm(dg-exact-extra)
            assert max(absE,absG)<1e-11,(t,i)
            assert norm(dm)>1e-12,(t,i,N)
            bias=rel(tangent,dm);predict=d*rho
            assert abs(bias-predict)<1e-6,(t,i,bias,predict)
            assert key!='WX' or (norm(dF)==0 and norm(dw)<1e-11), (t,i,norm(dF),norm(dw))
            rows.append(dict(tag=t,member=mid,role=x['member_role'][i],load=key,group=t in selected,
                d=d,rho=rho,nu=d*rho,N_H=N,signal_M=norm(dm),signal_G=norm(dg),gravity_effect=norm(dw),
                gravity_ratio=norm(dw)/norm(dm),corr=dw@dm/(norm(dw)*norm(dm)) if norm(dw)>1.e-15 else '',
                analytic_M_abs=absE,analytic_G_abs=absG,analytic_M_rel=absE/norm(dm),
                linear_rel=bias,pred_error=abs(bias-predict),fixed_peak_UZ=max(abs(dm[f%3==2]))*1000,
                coupled_peak_UZ=max(abs(dg[f%3==2]))*1000,force_increment=norm(dF)))
assert len(rows)==180 and len(ids)==90
writecsv(OUT/'linearization.csv',rows)
a=[r for r in rows if r['load']=='C06']
for part in ['all','upper_chord','lower_chord','web']:
    z=[r for r in a if part=='all' or r['role']==part]
    def quan(k):return tuple(round(v,7) for v in np.quantile([r[k] for r in z],[0,.5,1]))
    print(part,len(z),'rho',quan('rho'),'d',quan('d'),'nu',quan('nu'),'ratio',quan('gravity_ratio'),'over1',sum(r['gravity_ratio']>1 for r in z),'zero',sum(r['gravity_effect']<1.e-14 for r in z),'large',sum(r['nu']>.2 for r in z))
print('max',[(j,max(r[j] for r in rows)) for j in ['pred_error','analytic_M_abs','analytic_G_abs','analytic_M_rel']])
print('min',min(r['signal_M'] for r in rows), 'negative cosine',sum(r['corr']!='' and r['corr']<0 for r in a))
print('wind max abs',max(r['gravity_effect'] for r in rows if r['load']=='WX'))
print('rod1035',next(r for r in a if r['tag']==target and r['role']=='web'))
print('maxratio', max(a,key=lambda r:r['gravity_ratio']))
print('smaller',sum(r['signal_G']<r['signal_M']-1e-12 for r in a))
