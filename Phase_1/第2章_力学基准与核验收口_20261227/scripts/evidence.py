"""New matched tests, archival comparisons and independent counts. All functions read-only."""
from mechanics import *
import mapdl_receipts as ap
def evidence_ap(s,g,plan):
    tests=[];maps=[]
    for job,m,cases in [('pilot',s,ap.pilot_cases(s)),('recip',s,ap.reciprocal_cases(s)),('g25',g,ap.grid_cases(g))]:
        r,h=ap.check(job,m,cases);tests.extend(r);maps.append(h)
    p,r,b=maps;q,ids,w,a,d=equivalent(s)
    ix=np.setdiff1d(s.free,s.free[q])
    near=[max(abs((p[f'p8l{i}'][0]-p[f'p10l{i}'][0])[ix])) for i in range(1,4)]
    assert max(near)<1e-16
    gaps=[]
    for row in plan:
        if row['plan'] not in ('X','Y'): continue
        hit=next(t for t in tests if t['job']=='pilot' and t['member']==row['nearest'] and abs(t['loss']-row['d_best'])<1e-12)
        sel=np.r_[np.delete(s.free[s.z],list(map(s.dof,s.z)).index(row['remove'])),s.idx(204,'XY'.index(row['plan']))]
        u=p['p8l1'][0]-p[hit['case']][0]
        ref=norm(u[sel])
        diff=abs(ref-row['gap_um']*1e-6)
        assert diff<1e-12
        gaps.append(dict(remove=row['remove'],insert=row['insert'],competitor=hit['member'],d=hit['loss'],step=hit['step'],
                          py_um=row['gap_um'],apdl_um=ref*1e6,err_m=diff))
    adj=[]
    for j,name in enumerate('xy'):
        k=s.idx(207,2)
        for i in [8,10]:
            du=r[f'v{i}'+name][0][k]-r['v0'+name][0][k]
            check=(p[f'p{i}l1'][0]-p['p0l1'][0])[s.idx(204,j)]
            assert abs(du+check)<1e-15
            adj.append(dict(direction=name.upper(),member=i,heldout_207_Z_um=du*1e6,
                         source_204_horizontal_um=check*1e6,reciprocal_err_m=abs(du+check)))
    grid=[]
    for l in [1,2]:
        gn=lambda name:b[name+str(l)][0];gr=lambda name:b[name+str(l)][1]
        for full,equiv in [('full','base'),('fspr','spring'),('fboth','both'),('fbias','bias')]:
            dx=gn(full)-gn(equiv)
            f=g.F[0,l-1]*(1.001 if full=='fbias' else 1.)
            v=f/(20*np.median(g.k)) if full!='full' else 0.
            assert abs(v-dx[0])<1.e-12
            grid.append(dict(load=['C06','WX'][l-1],full=full,free_model=equiv,
                 force_node1X_N=f,ux_all_um=gn(full)[0]*1e6,ux_retained_um=gn(equiv)[0]*1e6,
                 du1_um=dx[0]*1e6,du_max_um=abs(dx).max()*1e6,
                 nontranslation_um=max(abs(dx.reshape(-1,3)-[v,0.,0.]).ravel())*1e6,
                 dNrec_max_N=max(abs(b[full+str(l)][3]-b[equiv+str(l)][3])),
                 dR_max_N=max(abs(gr(full)-gr(equiv)))))
    summary=dict(equiv66_m=near,swap_worst_m=max(x['err_m'] for x in gaps),
                 reciprocity_max_m=max(x['reciprocal_err_m'] for x in adj),
                 ansys_load1_gap_um=(p['p8l1'][0]-p['p10l1'][0])[s.free[q]]*1e6)
    return tests,gaps,adj,grid,summary,b
def scan85(s,sigma):
    """For every target and a common 15% loss, find nearest other after re-fitting its amplitude."""
    q,*_=equivalent(s)
    plans=[('Z','-',s.z)]+[('XY'[h],s.dof(s.z[i]),np.r_[np.delete(s.z,i),q[h]]) for i in range(len(s.z)) for h in range(2)]
    data=[];summary=[];initial=None
    for tag,drop,sel in plans:
        T=s.template(sel);cs=.15/(1-.15*s.rho)
        vals=[];size=[];hard=[]
        for i in range(s.m):
            y=T[:,i]*cs[i]
            D,d=fit(s,T,y,i);j=D.argmin()
            vals.append(D[j]/sigma);size.append(norm(y)/sigma)
            hard.append(np.sum(D<CT*sigma))
            data.append(dict(plan=tag,remove=drop,member=i+1,nearest=j+1,fit_d=d[j],
                  min_over_sigma=D[j]/sigma,health_over_sigma=norm(y)/sigma,unresolved=int(hard[-1])))
        D=np.array(vals);H=np.array(size)
        good=(D>=CT)&(H>=CT)
        if initial is None: initial=good.copy();initialD=D.copy()
        summary.append(dict(plan=tag,remove=drop,target8=D[7],both=int(sum(good)),new=int(sum(good&~initial)),
                     lost=int(sum(~good&initial)),median_nearest=np.median(D),higher=int(sum(D>initialD+1e-8)),
                     lower=int(sum(D<initialD-1e-8)),new_ids=' '.join(map(str,np.flatnonzero(good&~initial)+1)) or '-',
                     lost_ids=' '.join(map(str,np.flatnonzero(~good&initial)+1)) or '-'))
    return data,summary
def mechanism():
    detail=[];stats=[];checks=[]
    for name in ['gr1_01','airport_roof','grid_625']:
        s=base(name);L=s.F@s.C[5];F=np.c_[L,s.F[:,2]]
        N=s.k[:,None]*(s.Bf@s.lu.solve(F[s.free]))
        T=np.vstack([s.V[s.z]*n for n in N.T])
        Q=np.zeros((s.x.size,s.m))
        Q[3*s.c.T+2,np.arange(s.m)]=s.mass*s.gravity/2
        W=s.lu.solve(Q[s.free]);c=.15/(1-s.rho*.15)
        R=.15*(W+s.V*(s.k*c*np.einsum('ij,ij->j',s.Bf.T.toarray(),W)))
        Y=T*c+np.vstack([R[s.z],np.zeros_like(R[s.z])])
        x=np.clip(np.einsum('ij,ij->j',Y,T)/np.maximum(np.einsum('ij,ij->j',T,T),1e-90),
                  .1/(1-s.rho*.1),.25/(1-s.rho*.25))
        fitd=x/(1+s.rho*x)
        h,fix,opt=[norm(y,axis=0)/SIG for y in (Y,Y-T*c,Y-T*x)]
        assert np.all(opt<=fix+1e-9)
        for j,id in enumerate(s.mid):
            detail.append(dict(model=name,member=id,kind=s.role[j],G_loss=.15,health=h[j],M15=fix[j],
                              Mfit=opt[j],M_loss=fitd[j],detect_not_mechanism=int(h[j]>=CT and opt[j]<CT)))
        stats.append(dict(model=name,n=s.m,nZ=len(s.z),raw=4*len(s.z),health=sum(h>=CT),M15=sum(fix>=CT),
                          Mfit=sum(opt>=CT),detect_not_mechanism=sum((h>=CT)&(opt<CT)),
                          change=sum((fix>=CT)&(opt<CT)),both=sum((h>=CT)&(opt>=CT))))
        # Three representative members per structure plus the featured member; recompute from reassembled systems.
        for j in sorted({0,s.m//2,s.m-1}|({s.mid.index(100)} if s.m==625 else set())):
            fg=F.copy();fg[:,0]+=.15*Q[:,j]
            u0=s.direct(F)[0]
            ug=s.direct(fg,j,.15)[0]
            um=s.direct(F,j,fitd[j])[0]
            ix=s.free[s.z]
            err=max(abs((ug-u0)[ix].T.ravel()-Y[:,j]))
            b=norm((ug-um)[ix])/SIG
            assert abs(b-opt[j])<1e-7 and err<1e-12
            checks.append(dict(model=name,member=s.mid[j],max_du_err_m=err,Mfit_direct=b,dist_error=abs(b-opt[j])))
    return stats,detail,checks
def exchange25(g,raw):
    data=[];check=[]
    # Compute the matching d from nominal response directions; check both endpoints against reassembled models.
    sta=g.xyz;extra=g.row(77,0)
    T=g.template(sta,1)
    y=g.loss(129,.24,sta,1)
    _,b=fit(g,T,y,129)
    assert abs(b[479]-.10634432737119144)<1.e-11
    for i,d in [(129,.24),(479,.10634432737119144)]:
        for L in [1,2]:
            def one(tag,sel,drop):
                T=g.template(sel,L);y=g.loss(i,d,sel,L)
                ds,v=fit(g,T,y,i);j=ds.argmin()
                data.append(dict(truth=i+1,d=d,L=L,plan=tag,remove=drop,
                    raw=2*L*len(sel),nearest=j+1,d_fit=v[j],gap_um=ds[j]*1e6,D=ds[j]/SIG))
            one('regular',sta,'-');one('plus',np.r_[sta,extra],'-')
            if L==2:
                for j in range(len(sta)):
                    one('swap',np.r_[np.delete(sta,j),extra],g.dof(sta[j]))
    for l in [1,2]:
        u,v=[(raw[f'g{i}l{l}'][0]-raw['full'+str(l)][0])[g.free] for i in (130,480)]
        if l==1:assert norm((u-v)[sta])<1e-14
        check.append(dict(load=['C06','WX'][l-1],apdl_norm130_um=norm(u[sta])*1e6,
                          apdl_norm480_um=norm(v[sta])*1e6,apdl_gap_m=norm((u-v)[sta]),
                          apdl_77x_gap_um=(u-v)[extra]*1e6))
    return data,check


def scale_check():
    s=base('gr1_01')
    X=s.F[:,1:];f=X@np.array([.8,.35,.15,.25,.1,.3])
    G=np.zeros(s.x.size);np.add.at(G,3*s.c.ravel()+2,-np.repeat(s.mass*s.gravity*.5,2))
    Aall=np.column_stack([f,X,G,.45*X[:,1]+.6*X[:,2]])
    U=s.lu.solve(Aall[s.free])
    eps=(s.Bf@U)/s.L[:,None]
    R=(s.B.T@(s.k[:,None]*(s.Bf@U))-Aall)[s.fixed]
    rms=lambda x:norm(x)/np.sqrt(len(x))
    Z=np.vstack([U/(.02*rms(U[:,0])),eps/(.02*rms(eps[:,0]))])
    Z0=np.c_[np.zeros(len(Z)),Z[:,1:7]]
    designs=[Z0,np.c_[-Z[:,7],Z[:,1:7]],np.vstack([Z0,R[:,:7]/(.05*rms(R[:,0]))]),
             np.vstack([Z0,np.c_[-U[:,-1]/(.02*rms(U[:,-1])),np.zeros((len(U),6))]])]
    ranks=[int(np.linalg.matrix_rank(q)) for q in designs]
    a=rd(A/'metrics.json')['baseline_free_scale_probe']
    assert ranks==[6,7,7,7]==[v['likelihood_rank'] for v in a['scenarios'].values()]
    vals=[]
    for c in [.125,.5,1.5,2.,3.,8.]:
        u=splu(s.K*c).solve(c*f[s.free])
        e=(s.Bf@u)/s.L
        vals.append(dict(c=c,u_rel=rel(u,U[:,0]),e_rel=rel(e,eps[:,0])))
        assert max(vals[-1][k] for k in ['u_rel','e_rel'])<1e-12
    h=Z[:,7]
    ratio=norm(h-Z0@np.linalg.lstsq(Z0,h,rcond=None)[0])/norm(h)
    assert abs(ratio-a['self_weight_unabsorbed_whitened_observation_fraction'])<1e-10
    return dict(ranks=ranks,observed_unabsorbed=ratio,scales=vals)
def regenerate(root,plan,labels):
    """Reproduce truth streams without loading the inverse program or generating observations.
    Reconstruct threshold decisions solely from the calibration flag and archived prediction arrays.
    Uses the frozen batch design in Phase_3/Inverse_20261226/src/streams.py and execute.py.
    """
    def rng(*a):return np.random.Generator(np.random.PCG64(np.random.SeedSequence((20261226,plan['key'],*a))))
    gs=plan['graphs'];nt=len(gs)
    assert gs==list(range(25,55)) and 'levels' not in plan
    sums=np.array([rng(10,j).multinomial(n,[1./nt]*nt) for j,n in enumerate(plan['n'])]).T
    scores={code:[] for code in labels}
    for ix0,g in enumerate(gs):
        nn=sums[ix0];n=int(nn.sum())
        with np.load(use(I/f'models/g{g}.npz'),allow_pickle=False) as model:
            roles=model['role']
        state=np.repeat([0,1,2],nn)
        group=rng(20,g).integers(3,size=n)
        members=np.empty(n,dtype=int)
        for k,role in enumerate(['upper_chord','lower_chord','web']):
            loc=np.flatnonzero(group==k)
            members[loc]=rng(21,g,k).choice(np.flatnonzero(roles==role),size=len(loc))
        loss=rng(22,g).uniform(.10,.25,n);members[state!=2]=-1;loss[state!=2]=0.
        order=rng(24,g).permutation(n)
        token=rng(25,g).integers(0,2**63,n,dtype=np.uint64)
        truth=npz(root/f'truth/g{g}.npz');ids=npz(root/f'keys/g{g}.npz')
        assert all(np.array_equal(a,b) for a,b in [(token,truth.token),(token,ids.token),(state[order],truth.st),
                   (state[order]==0,ids.cal),(members[order],truth.t),(loss[order],truth.d)])
        for code in labels:
            with np.load(use(root/f'inferred/{code}_{g}.npz'),allow_pickle=False) as fn:
                assert np.array_equal(fn['token'],token)
                scores[code].append(fn['score'][ids.cal])
    cuts=rd(root/'cuts.json')
    for label in labels:
        x=np.sort(np.concatenate(scores[label]))
        for p in [960,995]:
            r=cuts[f'{label}_{p}'];m=(p*len(x)+999)//1000
            assert len(x)==r['n']==plan['n'][0] and m==r['rank'] and x[m-1]==r['tau']
            assert (x>x[m-1]).sum()==r['above'] and (x==x[m-1]).sum()==r['equal']
    return cuts
def score():
    results=[];pair=[];archive=[];cuts={}
    for name,labels in [('prior',['B']),('coupled_bias',['six_clean','six_all'])]:
        root=I/'runs'/name
        sealed=rd(root/'sealed.json');submitted=rd(root/'submitted.json')
        assert sealed['submit']==sha(root/'submitted.json') and sealed['cuts']==sha(use(root/'cuts.json'))
        assert submitted['start']==sha(use(root/'start.json')) and submitted['failures']==[]
        start=rd(root/'start.json')
        for key,path in [('code',I/'src'),('models',I/'models'),('menus',I/'models')]:
            for name0,expected in start[key].items():
                file=name0 if key=='code' else ('g'+name0+'.npz' if key=='models' else 'layout'+name0+'.json')
                assert sha(use(path/file))==expected,(name0,path)
        for g0 in range(25,55):
            for group,key in [('truth','truth'),('keys','keys')]:
                fn=f'g{g0}.npz'
                assert sha(use(root/group/fn))==submitted[key][fn]
            for label in labels:
                fn=f'{label}_{g0}.npz'
                assert sha(use(root/'inferred'/fn))==submitted['files'][fn]
                assert sha(use(root/'issued'/fn))==sealed['issued'][fn]
                nm=f'{label}_{g0}.json'
                assert sha(use(root/'channel'/nm))==submitted['mask'][nm]
        cuts[name]=regenerate(root,start['plan'],labels)
    for g in range(25,55):
        both=[]
        for path,cfg in [('prior','B'),('coupled_bias','six_clean'),('coupled_bias','six_all')]:
            root=I/'runs'/path
            t=npz(root/f'truth/g{g}.npz');issued=npz(root/f'issued/{cfg}_{g}.npz')
            a=npz(root/f'inferred/{cfg}_{g}.npz')
            assert np.array_equal(t.token,issued.token) and np.array_equal(t.token,a.token)
            assert len(np.unique(t.token))==len(t.st)
            alarm=a.score>cuts[path][cfg+'_960']['tau']
            write=alarm&(a.lead>0)&(a.dhat>0)
            assert np.array_equal(alarm,issued.alarm) and np.array_equal(a.pre*alarm[:,None],issued.issued)
            assert np.array_equal(write*a.lead,issued.write) and np.array_equal(write*a.dhat,issued.dwrite)
            assert np.array_equal(write&(a.score>cuts[path][cfg+'_995']['tau']),issued.strict)
            H=t.st==1;D=t.st==2;tr=t.t+1
            hit=D&issued.alarm&np.any(issued.issued==tr[:,None],axis=1)
            right=D&(issued.write==tr)
            assert np.all(~right | hit)
            cv=right&(a.lo<=t.d)&(t.d<=a.hi)
            archive.append(dict(g=g,config=cfg,ncal=sum(t.st==0),nh=sum(H),fa=sum(H&issued.alarm),nd=sum(D),
                         alert=sum(D&issued.alarm),hits3=sum(hit),hits1=sum(right),covered=sum(cv),
                         wrong=sum(D&(issued.write>0)&~right),defer=sum(D&(issued.write==0))))
            if path=='coupled_bias':both.append((right,cv,abs(issued.dwrite-t.d),a.hi-a.lo,t.token))
        (r1,c1,e1,l1,z1),(r2,c2,e2,l2,z2)=both
        assert np.array_equal(z1,z2)
        m=r1&r2
        pair.append(dict(g=g,n=m.sum(),before=c1[m].sum(),after=c2[m].sum(),lost=sum((c1&~c2)[m]),gained=sum((~c1&c2)[m]),
                         mae0_pp=100*e1[m].mean(),mae1_pp=100*e2[m].mean(),width0_pp=100*l1[m].mean(),width1_pp=100*l2[m].mean()))
    for path,cfg in [('prior','B'),('coupled_bias','six_clean'),('coupled_bias','six_all')]:
        rr=next(x for x in rows(I/'runs'/path/'summary.csv') if x['config']==cfg)
        r={k:int(sum(z[k] for z in archive if z['config']==cfg)) for k in list(archive[0])[2:]}
        for k in r:
            if k in rr:assert r[k]==int(rr[k]),(k,r[k],rr[k])
        r.update(alpha=r['fa']/r['nh'],R3=r['hits3']/r['nd'],cond=r['covered']/r['hits1'],joint_coverage=r['covered']/r['nd'])
        results.append(dict(config=cfg,**r))
    db=[]
    for kind,grp in [('cylinder',pair[:10]),('sphere',pair[10:20]),('flat',pair[20:]),('all',pair)]:
        h={k:sum(x[k] for x in grp) for k in ['n','before','after','lost','gained']}
        for k in ['mae0_pp','mae1_pp','width0_pp','width1_pp']:h[k]=sum(x[k]*x['n'] for x in grp)/h['n']
        db.append(dict(kind=kind,**h,p0=h['before']/h['n'],p1=h['after']/h['n'],decline=sum(x['before']>x['after'] for x in grp)))
    return results,pair,db,archive
def reading_boundary():
    """Count per-graph support direction using identical nominal N, with and without constrained load."""
    detail=[]
    for i in range(25,55):
        a=npz(G/(str(i)+'.npz'))
        meta=rd(I/f'runs/coupled_bias/channel/six_all_{i}.json')['meta']
        n=a.N;dif=a.xyz_m[a.connectivity[:,1]]-a.xyz_m[a.connectivity[:,0]];u=dif/norm(dif,axis=1)[:,None]
        f=a.force.reshape(2,-1).T;v=0*f
        for sign,k in [(-1,0),(1,1)]:
            for m in range(3):np.add.at(v,3*a.connectivity[:,k]+m,sign*u[:,m,None]*n)
        j=a.fixed[a.fixed%3!=2]
        x=norm(v[j],axis=1);y=norm((v-f)[j],axis=1)
        p=meta['support'];q=j[y.argmax()]
        assert norm(v[p]-meta['reactions'])<1e-5
        assert abs(norm(v[p])-x.max())<1e-8*max(x)
        idx=j[abs(x-x.max())<=1e-9*x.max()];idy=j[abs(y-y.max())<=1e-9*y.max()]
        name=lambda q:str(a.node_ids[q//3])+'-'+'XYZ'[q%3]
        detail.append(dict(g=i,stored=name(p),stored_N=norm(v[p]),stored_Fc_first_N=f[p,0],stored_Fc_second_N=f[p,1],
                     tie_set=' '.join(map(name,idx)),tie_count=len(idx),full=name(q),full_N=y.max(),full_ties=len(idy),
                     changed=int(p!=q),outside_tie=int(q not in idx),full_at_stored_N=norm(v[p]-f[p])))
    return detail
def chapter5():
    root=ROOT/'Phase_4/Dataset/试验方案设计/1_杆件级损伤反演/1_已知杆件损伤程度识别/outputs_round3'
    txt=use(root/'round3_summary.txt').read_text('utf-8-sig')
    tab=rows(root/'reports/fe_coverage_report.csv')
    rs=[x for x in tab if x['search_kind']=='main']
    assert len(rs)==59 and len(set(x['row_id'] for x in rs))==59
    for row in rs:
        v,lo,hi=(float(row[k]) for k in ['M1_delta_exp_pct','M1_fe_min_pct','M1_fe_max_pct'])
        assert ('exp_more_negative_than_fe_range' if v<lo else 'exp_more_positive_than_fe_range' if v>hi else 'inside_fe_range')==row['coverage_status']
    counts=dict(Counter(x['coverage_status'] for x in rs))
    assert all(f'{k}：{v}' in txt for k,v in counts.items())
    return counts


def mass_example():
    """Two previously featured members only. Illustrates mass dependence, not a modal inverse test."""
    from scipy.linalg import eigh
    out=[]
    for name,mid in [('gr1_01',8),('grid_625',100)]:
        s=base(name);idx=s.mid.index(mid)
        mr=np.zeros(len(s.ids));np.add.at(mr,s.c.ravel(),np.repeat(.5*s.mass,2))
        ma=-s.F[2::3,0]/s.gravity-mr
        assert ma.min()>-1e-9
        ma=np.maximum(ma,0.)
        for h in [0,1]:
            modes=[]
            for c,d in [(0.,0.),(.15,0.),(.15,.15)]:
                mass=mr+h*ma
                mass[s.c[idx]]-=.5*d*s.mass[idx]
                k=s.k.copy();k[idx]*=(1-c)
                K=(s.Bf.T@diags(k)@s.Bf).toarray()
                w=np.diag(mass.repeat(3)[s.free])
                vals,phi=eigh(K,w,subset_by_index=[0,7])
                assert vals.min()>0 and np.all(mass>0)
                eq=norm(K@phi-(w@phi)*vals,axis=0)/norm((w@phi)*vals,axis=0)
                assert max(eq)<1.e-8
                modes.append((np.sqrt(vals)/(2*np.pi),phi,w,eq))
            f,P,M,eq0=modes[0]
            for scenario,(u,p,w,eq) in zip(['E','A'],modes[1:]):
                mac=(P.T@(M@p))**2/(np.sum(P*(M@P),axis=0)[:,None]*np.sum(p*(M@p),axis=0))
                assert np.array_equal(mac[:2].argmax(1),[0,1]) and min(np.diag(mac)[:2])>.999
                for j in range(2):
                    out.append(dict(model=name,member=mid,loss=.15,type=scenario,steel_kg=mr.sum(),fixed_roof_kg=h*ma.sum(),
                       mode=j+1,f0_Hz=f[j],f1_Hz=u[j],df_pct=100*(u[j]/f[j]-1),mac=mac[j,j],
                       next_mac=np.sort(mac[j])[-2],max_eigen_res=max(max(eq0),max(eq))))
    return out



def extra_checks(s,g,grid,swaps,curve,sigma):
    """Check selected optimum states against MAPDL vectors, never use them to choose a rival."""
    a,p=ap.check('edge85',s,ap.pilot_edge_cases(s))
    b,t=ap.check('edge25',g,ap.grid_edge_cases(g))
    result=[]
    sel=np.r_[s.z[s.z!=s.row(403,2)],s.row(204,0)]
    for j,k in [(20,5),(25,59)]:
        v=next(x for x in curve if abs(x['d']-j*.01)<1e-12)
        ref=norm((p[f'e{j}_8'][0]-p[f'e{j}_{k}'][0])[s.free[sel]])
        assert int(v['X_nearest'])==k
        other=next(x for x in a if x['case']==f'e{j}_{k}')
        assert abs(v['X_fit_d']-other['loss'])<1e-12
        diff=abs(ref-v['X_D']*sigma)
        assert diff<1.e-12
        result.append(dict(geometry='85',layout='swap',remove='403-Z',insert='204-X',truth=8,d=v['d'],nearest=k,
              fit_d=other['loss'],apdl_gap_um=ref*1e6,py_D=v['X_D'],apdl_D=ref/sigma,abs_err_m=diff))
    assert result[0]['apdl_D']>CT>result[1]['apdl_D']
    sta=g.xyz;extra=g.row(77,0)
    removed={g.dof(r):i for i,r in enumerate(sta)}
    for v in swaps:
        if v['L']!=2 or v['plan']=='plus':continue
        i,j=int(v['truth']),int(v['nearest'])
        pick=sta if v['plan']=='regular' else np.r_[np.delete(sta,removed[v['remove']]),extra]
        errs=[]
        for l in (1,2):
            p1=grid[f'g{i}l{l}'][0];p2=t[f't{j}l{l}'][0]
            spec=next(r for r in b if r['case']==f't{j}l{l}')
            assert abs(v['d_fit']-spec['loss'])<1e-12
            errs.append((p1-p2)[g.free[pick]])
        ref=norm(np.concatenate(errs));diff=abs(ref-v['gap_um']*1e-6)
        assert diff<1.e-12
        result.append(dict(geometry='G25',layout=v['plan'],remove=v['remove'],insert='77-X' if v['plan']=='swap' else '-',
               truth=i,d=v['d'],nearest=j,fit_d=v['d_fit'],apdl_gap_um=ref*1e6,py_D=v['D'],apdl_D=ref/SIG,abs_err_m=diff))
    assert len(result)==694
    return a+b,result

