"""Recompute the Chapter 2 diagnostic cases from immutable input, with no solver calls.
Default compares in memory. --build writes only data/ in this revision."""
import sys,os
from pathlib import Path
if not __debug__: raise RuntimeError("Keep assertions enabled")
sys.dont_write_bytecode=True
DEST=Path(__file__).resolve().parents[1]
from models import *
from scipy.linalg import eigh
from scipy.special import ndtr
from fractions import Fraction
import baseline_mapdl as ap
assert HERE==DEST/'inputs'/'基准'
def maxi(a):return float(np.max(np.abs(a)))
def heat():
    """Compare like-with-like (spring ground reaction in place of the released reaction)."""
    s=g25()
    assert np.array_equal(s.fixed[s.fixed%3==0],[s.idx(1,0)])
    vals={};cases={};stats={}
    for name,fun in [('g25',ap.grid_cases),('edge25',ap.grid_edge_cases)]:
        plan=fun(s)
        receipt,states=ap.check(name,s,plan)
        vals.update(states);cases.update({c.key:c for c in plan});stats.update({r['case']:r for r in receipt})
    assert len(vals)==len(cases)==len(stats)==34
    k=20*np.median(s.k)
    U={}
    for c in cases.values():
        U[c.key]=[u.ravel() for u in s.direct(c.F,c.i,c.d,c.temp*12e-6,c.spr)]
    info=[];dif=[]
    specs=[('warm','全杆升温'),('diff','上下弦温差'),('spring','仅水平弹簧'),('gradsp','温差与弹簧'),
           ('temp','均温与温差'),('both','均温、温差与弹簧'),('bias','再增载0.1%'),
           ('fspr','仅水平弹簧（完整外力）'),('fboth','均温、温差与弹簧（完整外力）'),('fbias','再增载0.1%（完整外力）')]
    for tag,cond in specs:
        for j in range(2):
            p=tag+str(j+1); b=('full' if tag.startswith('f') else 'base')+str(j+1)
            h=stats[p];v=vals[p];c=cases[p]
            # A displacement-recovered FEA axial force includes the thermal eigenstrain.
            an=[v[l]-vals[b][l] for l in (0,3,1,2)]
            du,dn,dr=[x-y for x,y in zip(U[p],U[b])]
            ea,eb,ec,ed=[maxi(x-y) for x,y in zip(an,[du,dn,dr,dn])]
            assert ea<1.e-12 and max(eb,ec)<1.e-5
            assert max(h[t] for t in ['u_rel','N_rel','R_rel'])<1.e-11
            if tag in ('spring','fspr'):
                # Replacing the only X restraint adds a rigid translation, N and R unchanged.
                assert maxi(du.reshape(-1,3)-[du[0],0,0])<1e-12 and max(maxi(dn),maxi(dr))<1e-5
            info.append(dict(key=p,ref=b,action=cond,load=['C06','WX'][j],job=h['job'],step=h['step'],
              max_delta_u_um=maxi(du)*1e6,max_delta_N_N=maxi(dn),max_delta_R_N=maxi(dr),delta_1X_um=du[0]*1e6,
              u_rel=h['u_rel'],recovered_N_rel=h['N_rel'],R_rel=h['R_rel'],native_N_rel=h['native_rel'],
              err_delta_u_m=ea,err_delta_recovered_N_N=eb,err_delta_R_N=ec,err_delta_native_N_N=ed,
              u_rel_delta=rel(an[0],du),N_rel_delta=None if maxi(dn)<1e-5 else rel(an[1],dn),
              R_rel_delta=None if maxi(dr)<1e-5 else rel(an[2],dr)))
    for j in range(2):
        for a,b in [('fspr','spring'),('fboth','both'),('fbias','bias')]:
            p=a+str(j+1);q=b+str(j+1)
            load=(cases[p].F-cases[q].F)[0]; ref=load/k
            dx=vals[p][0]-vals[q][0]
            err=maxi(dx.reshape(-1,3)-[ref,0,0])
            assert err<1e-12 and maxi(vals[p][3]-vals[q][3])<1e-5
            dif.append(dict(load=['C06','WX'][j],case_full=p,case_free=q,k_N_m=k,F1X_N=load,
                        expected_um=ref*1e6,observed_um=dx[0]*1e6,non_translation_m=err,
                        max_dN_N=maxi(vals[p][3]-vals[q][3])))
    brief=[]
    for tag,cond in specs[:4]:
        lines=[r for r in info if r['key'][:-1]==tag]
        brief.append(dict(action=cond,**{x:max(r[x] for r in lines) for x in ('u_rel','native_N_rel',
                  'recovered_N_rel','R_rel','err_delta_u_m','err_delta_recovered_N_N','err_delta_R_N','err_delta_native_N_N','max_delta_u_um')}))
    return info,dif,brief


def crossing():
    """Exact lower envelope of quadratic pieces in the monotone response coordinate.
    Work in noise units to avoid near-zero polynomial scales. No sampling for roots."""
    s=pilot()
    meta,layouts,allfits=compare204(s)
    assert len(layouts)==463 and len(allfits)==38892
    for r,path in [(layouts,'figures/204_等预算463种布置.csv'),(allfits,'data/204_全部竞争杆_38892次拟合.csv')]:
        assert render_csv(r).encode('utf8')==(HERE/path).read_bytes()
    sd=meta['sigma_delta_um']/1e6
    q,ids,w,a,d=equivalent(s)
    assert np.allclose(s.F[s.free[q]],0)
    sel=np.r_[s.z[s.z!=s.row(403,2)],q[0]]
    T=s.template(sel)/sd; m=7; u=T[:,m]
    lo=.10/(1-.10*s.rho);hi=.25/(1-.25*s.rho)
    low,high=lo[m],hi[m]
    def d8(t):return float(t/(1+s.rho[m]*t))
    def root(coef,left,right):
        r=[]
        for t in np.roots(coef):
            if abs(t.imag)<1e-10 and left<t.real<right:r.append(float(t.real))
        return r
    def get(t):
        g,best=fit(s,T,t*u,m)
        j=int(np.argmin(g))
        return j,float(g[j]),best,g
    pieces=[]
    for j in range(s.m):
        if j==m:continue
        v=T[:,j]; vv=v@v
        proj=(u@v)/vv if vv else 0
        splits=[low,high]
        if proj>0:splits+= [c/proj for c in [lo[j],hi[j]] if low<c/proj<high]
        splits.sort()
        for l,r in zip(splits,splits[1:]):
            h=proj*.5*(l+r)
            if h<=lo[j]:z,y,kind=u,-lo[j]*v,'下限'
            elif h>=hi[j]:z,y,kind=u,-hi[j]*v,'上限'
            else:z,y,kind=u-proj*v,np.zeros_like(u),'内部'
            poly=np.array([z@z,2*z@y,y@y])
            pieces.append((j,l,r,kind,poly))
    cuts={low,high}
    for h,(j,l,r,kind,poly) in enumerate(pieces):
        cuts.update([l,r]);cuts.update(root(poly-[0,0,CT**2],l,r))
        for k,lb,rb,knd,pol in pieces[h+1:]:
            if j!=k and max(l,lb)<min(r,rb):cuts.update(root(poly-pol,max(l,lb),min(r,rb)))
    cuts=sorted(cuts);runs=[]
    for l,r in zip(cuts,cuts[1:]):
        if r-l<5e-13:continue
        t=.5*(l+r);j,mind,est,g=get(t)
        piece=next(p for p in pieces if p[0]==j and p[1]<=t<=p[2])
        assert abs(mind**2-np.polyval(piece[-1],t))<1e-9
        k=(j,piece[3],int(mind>=CT))
        if runs and runs[-1][0]==k:runs[-1][-1]=r
        else:runs.append([k,l,r])
    final=[];check=[]
    def reassembled(t,j):
        a=d8(t);_,D,est,g=get(t)
        y=s.direct(i=m,d=a,F=s.F[:,0])[0]-s.direct(i=j,d=est[j],F=s.F[:,0])[0]
        rr=norm(y[s.free[sel]])/sd
        assert abs(rr-g[j])<1e-7 and abs(rr-D)<1e-7
        check.append(dict(d=a,other=j+1,fit_d=est[j],D_min=D,D_direct=rr,abs_err=abs(rr-D)))
    for i,((j,kind,ok),l,r) in enumerate(runs):
        for t in (l,.5*(l+r),r):reassembled(t,j)
        _,a1,b1,g1=get(l);_,a2,b2,g2=get(r)
        if i>0:
            (k,_,ok0),_,end=runs[i-1]
            assert abs(l-end)<1e-9
            if k!=j:assert abs(g1[k]-g1[j])<1e-7
            if ok0!=ok:assert abs(a1-CT)<1e-7
        final.append(dict(from_pct=100*d8(l),to_pct=100*d8(r),other=j+1,projection=kind,
          fit_from_pct=100*b1[j],fit_to_pct=100*b2[j],D_from=a1,D_to=a2,passes_interior=ok))
    ok=[(v['from_pct'],v['to_pct']) for v in final if v['passes_interior']]
    old=next(k for k in rows(HERE/'data/204_折减率连续区间.csv') if k['plan']=='X' and k['remove']=='403-Z')
    assert abs(ok[0][0]/100-float(old['admissible_from']))<1e-8
    assert abs(ok[-1][1]/100-float(old['admissible_to']))<1e-8
    endpoint=[f for f in rows(HERE/'data/ANSYS_补核694个间距.csv') if f['geometry']=='85' and f['layout']=='swap']
    for v in endpoint:
        h=float(v['d']);t=h/(1-h*s.rho[7]);j,g,best,_=get(t)
        assert j+1==int(v['nearest']) and abs(float(v['apdl_D'])-g)<1e-7
    assert len(endpoint)==2
    facts=[]
    for name,ix in [('原竖向',s.z),('换入204-X',sel),('换入204-Y',np.r_[sel[:-1],q[1]])]:
        Q=s.template(ix)/sd
        for t in [.10,.15,.20,.25]:
            target=Q[:,7]*t/(1-t*s.rho[7]);g,best=fit(s,Q,target,7)
            j=np.argmin(g);g10=g[9]
            # Equal-prior binary accuracy for a pair of fixed means and common covariance.
            facts.append(dict(layout=name,d=t,nearest=j+1,other_d=best[j],min_gap_um=g[j]*sd*1e6,D_min=g[j],
                       D0=norm(target),D10=g10,near_ids=' '.join(map(str,np.where(g<CT)[0]+1)) or '-',
                       P_best_equal_pair=ndtr(g[j]/2),P_best_equal_pair_8_10=ndtr(g10/2)))
    return final,check,facts,meta


def gm():
    """Independent check using four initial reassemblies and a refit check per rod. No rank-one formula
    or template derivative enters the two endpoints or the self-weight response."""
    source=rows(HERE/'data/GM_逐杆1046例.csv')
    orig={(r['model'],int(r['member'])):r for r in source}
    assert len(orig)==1046
    detail=[];summary=[];hist=[];near=[]
    for name in ('gr1_01','airport_roof','grid_625'):
        s=base(name); F=np.c_[s.F@s.C[5],s.F[:,2]]
        obs=s.free[s.z]
        H=s.direct(F)[0][obs]
        X=[]
        xraw={o["id"]:o["xyz_m"] for o in json.loads((A/(name+".json")).read_text("utf-8-sig"),parse_float=Fraction)["model"]["nodes"]}
        for j,mid in enumerate(s.mid):
            # The removal of a fraction of downward weight adds upward forces to the 2 ends.
            delta=.15*s.mass[j]*s.gravity
            unit=np.zeros(s.x.size);unit[3*s.c[j]+2]=.5
            G=F.copy();G[:,0]+=delta*unit
            def solve(load,d):return s.direct(load,j,d)[0][obs]
            UG=solve(G,.15)
            zz=solve(np.column_stack((F,unit)),.15)
            UM=zz[:,:2]
            W=zz[:,2]
            assert maxi(UG-UM-np.c_[W*delta,np.zeros(len(obs))])<1e-11
            a=solve(F,.10);b=solve(F,.25)
            v=b-a; vv=(v*v).sum()
            # A vanishing segment has no meaningful best-fit amplitude. Use a fixed
            # interior reference for a distance check only. Certify its geometry.
            flat=norm(v)<1.e-12
            if flat:
                assert norm(v)<1.e-13
                beta=0.0
            else:
                assert norm(v)>1.e-9
                beta=np.clip(((UG-a)*v).sum()/vv,0.,1.)
            d0=.10/(1-.10*s.rho[j]);d1=.25/(1-.25*s.rho[j])
            amp=d0+(d1-d0)*beta
            dhat=amp/(1+s.rho[j]*amp)
            if flat:
                dhat=.15
                uopt=UM
                near.append(local_certificate(s,j,F,xraw,norm(v),gt=orig[name,int(mid)]))
            else:uopt=a+beta*v
            mfit=norm(UG-uopt)
            # Confirm inversion of the nonlinear damage coefficient by fresh solution.
            check=solve(F,dhat)
            assert maxi(uopt-check)<1e-11
            h=norm(UG-H);fix=norm(UG-UM)
            assert mfit<=fix+1e-11
            gt=orig[name,int(mid)]
            err=max(abs(h/SIG-float(gt['health'])),abs(fix/SIG-float(gt['M15'])),
                    abs(mfit/SIG-float(gt['Mfit'])),abs(norm(UG-check)/SIG-float(gt['Mfit'])))
            assert err<1.e-6,(name,mid,err)
            if not flat:assert abs(dhat-float(gt['M_loss']))<1e-5,(name,mid,dhat,gt['M_loss'])
            X.append(dict(model=name,member=int(mid),role=s.role[j],Z=len(obs),mass_kg=s.mass[j],
                          total_weight_fraction=s.mass[j]/s.mass.sum(),lost_N=delta,unit_um_N=norm(W)*1.e6,
                          unit_rms_um_N=norm(W)*1.e6/np.sqrt(len(obs)),
                          D_health=h/SIG,D_same=fix/SIG,D_free=mfit/SIG,d_M=None if flat else dhat,endpoint_span_m=norm(v),
                          gap_um=mfit*1e6,gap_same_um=fix*1e6,critical_sigma_um=mfit*1e6/(CT*np.sqrt(2)),
                          retained=(mfit/fix if fix>1e-14 else None),Dcheck_err=err,
                          reassembled_m=maxi(uopt-check),M_bound='unresolved' if flat else ('lower' if beta==0 else ('upper' if beta==1 else 'interior'))))
        detail.extend(X)
        def col(k):return np.array([v[k] for v in X if v[k] is not None],dtype=float)
        p=col('critical_sigma_um')
        assert len(p)==s.m
        summary.append(dict(model=name,total=s.m,z=len(s.z),**{'med_'+k:float(np.median(col(k))) for k in
                  ('mass_kg','total_weight_fraction','lost_N','unit_um_N','unit_rms_um_N','gap_same_um','gap_um','retained','critical_sigma_um')},
                  nonzero=len(col('retained')),lower=sum(z['M_bound']=='lower' for z in X),upper=sum(z['M_bound']=='upper' for z in X),
                  max_sigma_um=p.max(),healthy=sum(col('D_health')>=CT),same_M=sum(col('D_same')>=CT),
                  refit_M=sum(col('D_free')>=CT),health_not_refit=sum((col('D_health')>=CT)&(col('D_free')<CT)),
                  err_D=col('Dcheck_err').max(),err_m=col('reassembled_m').max()))
        for level in [.1,.25,.5,1.,1.25,2.5,5.,7.5,10.,20.,50.,100.]:
            n=int(sum(p>=level))
            hist.append(dict(model=name,bars=s.m,sigma_frame_um=level,sigma_diff_um=np.sqrt(2)*level,
                             count=n,ratio=n/s.m))
        for z in rows(HERE/'figures/GM_单帧误差统计.csv'):
            if z['model']==name: assert sum(p>=float(z['sigma_frame_um']))==int(z['count'])
    assert len(near)==14 and sum(v["exact_coplanar"] for v in near)==10
    return detail,summary,hist,near


def modal():
    """Lumped translational masses, no ball/fixture inertia. Whiten M for an independent
    real symmetric eigenproblem. Match by mass-weighted modal assurance criterion."""
    ref={(r['model'],r['type'],int(float(r['fixed_roof_kg'])>0)):float(r['df_pct'])
         for r in rows(HERE/'data/质量与频率_两座算例.csv') if int(r['mode'])==2}
    ans=[]
    for code,mid in [('gr1_01',8),('grid_625',100)]:
        s=base(code);i=s.mid.index(mid)
        pr=rd(A/(code+'.json'))['provenance']
        assert pr['dead_superimposed_n_m2']==350
        m0=np.bincount(s.c.ravel(),weights=np.repeat(.5*s.mass,2),minlength=len(s.ids))
        mg=np.zeros_like(m0)
        mg[[s.ix[x] for x in pr['upper_loaded_node_ids']]]=pr['nominal_parcel_m2']/s.gravity
        assert maxi((m0+350*mg)*s.gravity+s.F[2::3,0])<1.e-7
        def mm(phi,p,m):
            return ((phi.T@(m[:,None]*p))**2/
                   ((phi**2).T@m)[:,None]/((p**2).T@m)[None,:])
        initial=None
        for roof in [0.,.175,.35,.70,1.05,1.40]:
            solutions=[]
            for sc in ['H','M','G']:
                k=s.k.copy()
                if sc!='H':k[i]*=.85
                u=m0+roof*1000*mg
                if sc=='G':u[s.c[i]]-=.075*s.mass[i]
                masses=u.repeat(3)[s.free]; v=1/np.sqrt(masses)
                K=(s.Bf.T@diags(k)@s.Bf).toarray()
                lam,y=eigh((v[:,None]*K)*v[None,:],subset_by_index=[0,7])
                assert lam.min()>0
                phi=v[:,None]*y; b=(masses[:,None]*phi)*lam
                residual=max(norm(K@phi-b,axis=0)/norm(b,axis=0))
                assert residual<1.e-7
                solutions.append((np.sqrt(lam)/(2*np.pi),phi,masses,residual))
            f,P,m,_=solutions[0]
            if initial is None: initial=(P,m)
            row=dict(model=code,member=mid,roof_kN_m2=roof,roof_kg=roof*1000*mg.sum(),member_kg=m0.sum(),
                     f0_Hz=f[1],max_residual=max(z[-1] for z in solutions))
            anchor=mm(initial[0],P,initial[1])[1]
            row.update(healthy_bare_to_this_mode=int(np.argmax(anchor))+1,MAC_bare_to_this_2=anchor[1])
            for label,(fj,p,_,e) in zip(['M','G'],solutions[1:]):
                mac=mm(P,p,m)
                assert np.array_equal(mac[:2].argmax(1),[0,1]) and np.argmax(mac[:,1])==1
                assert mac[1,1]>.99
                delta=100*(fj[1]/f[1]-1)
                row[label+'_Hz']=fj[1];row[label+'_pct']=delta
                row[label+'_MAC']=mac[1,1];row[label+'_runner']=np.sort(mac[1])[-2]
                if roof in (0.,.35):
                    assert abs(delta-ref[code,{'M':'E','G':'A'}[label],int(roof>0)])<1.e-7
            row['G_minus_M_pp']=row['G_pct']-row['M_pct']
            ans.append(row)
    return ans


def local_certificate(s,j,F,xraw,span,gt):
    """Exact 2D determinants in decimal coordinates BEFORE normalizing directions.
    Find a horizontal virtual motion affecting only member j, within stated precision."""
    p=int(s.free[np.argmax(abs(s.V[:,j]))]//3);nid=int(s.ids[p])
    assert p in s.c[j] and s.idx(nid,0) in s.free and s.idx(nid,1) in s.free
    parts=[];adj=[]
    for k in np.flatnonzero((s.c==p).any(1)):
        a,b=s.c[k];r=int(s.ids[a if b==p else b])
        h=tuple(b-a for a,b in zip(xraw[nid][:2],xraw[r][:2]))
        if k==j:target=h
        else:
            adj.append(str(s.mid[k]))
            if any(h):parts.append(h)
    det=lambda a,b:a[0]*b[1]-a[1]*b[0]
    md=max(abs(det(parts[0],h)) for h in parts)
    tg=abs(det(parts[0],target));assert tg>0
    eta=float(md/tg);assert eta<1.e-12
    z=np.zeros(len(s.free));ix=[s.row(nid,e) for e in [0,1]]
    z[ix]=[float(-parts[0][1]),float(parts[0][0])]
    z/=float((s.Bf@z)[j]);I=np.eye(1,s.m,j).ravel()
    other=maxi(s.Bf@z-I)
    assert other<1e-12 and rel(s.V[:,j],z/s.k[j])<1.e-8
    fH=s.direct(F);fM=s.direct(F,j,.15)
    U=fM[0]-fH[0]
    change=U.reshape(-1,3,2)[p,:2]*1.e6
    return dict(model=s.m,member=s.mid[j],ends=' '.join(str(q) for q in s.ids[s.c[j]]),node=nid,
                other_members=' '.join(adj),exact_coplanar=int(md==0),max_other_det_m2=float(md),
                target_det_m2=float(tg),det_ratio=eta,max_other_unit_elongation=other,
                z_span_m=span,N0_C06_N=fH[1][j,0],N0_WX_N=fH[1][j,1],
                ux_C06_um=change[0,0],uy_C06_um=change[1,0],ux_WX_um=change[0,1],uy_WX_um=change[1,1],
                max_abs_dz_m=maxi(U[s.free[s.z]]),reference_D=float(gt['Mfit']),archived_fit_ignore=float(gt['M_loss']))


def compute():
    import mapdl_focus as mc
    print('R1: G25 thermal, released point force and spring',flush=True)
    heatdata,shift,brief=heat()
    print('R2: 463 layouts, 38892 alternatives, analytic switching',flush=True)
    envelope,check,questions,meta=crossing()
    print('R3: reassembly, gravity and two endpoints for 1046 members',flush=True)
    gmdata,stats,hist,flat=gm()
    print('R4: paired modes at 6 roof masses on 2 structures',flush=True)
    modes=modal()
    print('R5: MAPDL archive verification and comparison (no launch)',flush=True)
    totals,changes=mc.check_static()
    freq,fs=mc.check_modal()
    milestones=dict(sigma_delta_um=meta['sigma_delta_um'],limit=CT,required_um=meta['sigma_delta_um']*CT,
        G25_checks=brief,max_switch_error=max(v['abs_err'] for v in check),gm=stats,
        flat_count=len(flat),flat_exact=sum(v['exact_coplanar'] for v in flat),
        flat_max_span_m=max(v['z_span_m'] for v in flat),
        other_min_span_m=min(v['endpoint_span_m'] for v in gmdata if v['d_M'] is not None),
        static_states=len(totals),modal_cases=len(freq)//8,frequencies=len(freq),
        mapdl_max={k:max(r[k] for r in totals) for k in ['u_rel','N_rel','native_rel','R_rel','balance_N','moment_Nm','F_rel']},
        max_D_err=max(r['abs_D_err'] for r in changes),
        max_delta_N_N_native=max(v['max_abs_Ninc_native_err_N'] for v in changes),
        max_delta_N_N_rec=max(v['max_abs_Ninc_rec_err_N'] for v in changes),
        max_rel_f=max(r['rel_f'] for r in freq),min_second_MAC=min(r['mac'] for r in freq if r['mode']==2),
        max_modal_residual=max(r['eig_residual'] for r in freq),max_shift_err_pp=max(u['abs_err_pp'] for u in fs))
    tables={'R1_G25状态与增量':heatdata,'R1_支座平移':shift,'R1_正文四行':brief,
            'R2_候选转换':envelope,'R2_分段端点重装':check,'R2_代表布置与折减率':questions,
            'R3_逐杆独立重装':gmdata,'R3_减重与单位力响应':stats,'R3_误差水平与根数':hist,
            'R3_竖向失敏杆':flat,'R4_附重与二阶频移':modes,
            'R5_ANSYS静力总量':totals,'R5_ANSYS两载差分':changes,
            'R5_ANSYS频率与振型':freq,'R5_ANSYS二阶频移':fs}
    return {**{k+'.csv':render_csv(v).encode('utf8') for k,v in tables.items()},
            'summary.json':render_json(milestones).encode('utf8')}
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--build'])
    results=compute()
    build=sys.argv[1:]==['--build']
    for key,val in results.items():
        name=DEST/'data'/key
        if build:name.write_bytes(val)
        else:assert name.read_bytes()==val,key
    print('Generated' if build else 'Verified',len(results),'diagnostic outputs')

