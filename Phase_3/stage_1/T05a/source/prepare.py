"""Read only one open development graph. Reassemble its nominal axial forces in SI."""
import sys, os, io, time, json, csv, hashlib, datetime, traceback, platform
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
import numpy as np
import threadpoolctl, psutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode and len(sys.argv)==1
assert HERE==ROOT/'Phase_3/stage_1/T05a/source'
tag='dev_C2_S1_01'
BASE=ROOT/'Phase_2/stage_2/02'
DEV=BASE/'learning/dev'
dest=DEV/tag
allow={
    DEV/'catalog.json':'021ea66cc74139390944feaee2667cd13c496469f2f2658a668635a21fc448fd',
    BASE/'coefficients.csv':'1581d82d4ff0d95e81f6a2f9f41e7e69e15bd7602f207c32275fe4de46e1589b',
    dest/'main_x.npz':'10eb368495506fc7a0c6e66af58a9dd54d2bf4bb950825f7f77c16c0036ea26f',
    dest/'main_y.npz':'3d245583a2074158843bb0a41b1051626f50432074559ca051e051a7500f6ee3',
    HERE/'plan.md':'05dc68e22b85ec0978eed45235cd88de0ffc413ec910f4050d91a7224e814c73',
    HERE/'prepare.py':None}
assert all(p.resolve()==p for p in allow)
def short(p):return p.relative_to(ROOT).as_posix()
def sha(b):return hashlib.sha256(b).hexdigest()
def pools():
    t=threadpoolctl.threadpool_info()
    assert t and all(a['num_threads']==1 for a in t)
    return t
stamp=datetime.datetime.now().astimezone()
log=HERE/'logs'/stamp.strftime('%Y%m%d_%H%M%S_%f')
log.mkdir(parents=True,exist_ok=False)
outputs={HERE/(name+'.csv') for name in ('members','specimens','checks','groups','reversals','choices','endpoints')}
outputs.add(HERE/'summary.json')
assert all(p.resolve()==p for p in outputs)
events=[]
def monitor(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if ROOT not in p.parents:return
    writing=bool(args[2]&(os.O_RDWR|os.O_WRONLY|os.O_APPEND|os.O_TRUNC|os.O_CREAT))
    ok=(not writing and p in allow) or p in outputs or log in p.parents
    events.append([short(p),'write' if writing else 'read',int(ok)])
    if not ok:raise PermissionError(short(p))
sys.addaudithook(monitor)
def put(p,b):
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('archive mismatch: '+short(p))
    else:
        with p.open('xb') as h:h.write(b)
def jbytes(z):return (json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
def tab(data):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    return buf.getvalue().encode()
def peak(x):return float(np.max(np.abs(x)))
def all_stats(N,P,kind):
    for k in ('all',)+kinds:
        q=np.ones(336,bool) if k=='all' else kind==k
        for j,label in enumerate(loads):
            z=N[:,j]
            m=q&(z<0)
            b=-z[m]/P[m]
            yield dict(kind=k,load=label,n=int(q.sum()),tension=int((q&(z>0)).sum()),compression=int(m.sum()),
                       zero=int((q&(z==0)).sum()),abs_below_100N=int((q&(abs(z)<100)).sum()),
                       compress_beta_median=np.median(b) if b.size else '',compress_beta_max=np.max(b) if b.size else '')
def reversals(N,kind):
    for k in ('all',)+kinds:
        q=np.ones(336,bool) if k=='all' else kind==k
        for threshold in (100,1000):
            for a,b in ((2,3),(0,1),(0,2)):
                first,second=N[:,a],N[:,b]
                enough=q&(np.minimum(abs(first),abs(second))>=threshold)
                minus_plus=enough&(first<0)&(second>0)
                plus_minus=enough&(first>0)&(second<0)
                yield dict(kind=k,N_min=threshold,first=loads[a],second=loads[b],n=int(q.sum()),
                           weak=int((q&~enough).sum()),enough_same=int((enough&(first*second>0)).sum()),
                           reverse=int((minus_plus|plus_minus).sum()),compression_to_tension=int(minus_plus.sum()),
                           tension_to_compression=int(plus_minus.sum()))
def select(z,N,P,kind):
    chosen={}
    choices=[]
    def highest(rule,mask,score,dec):
        pool=np.flatnonzero(mask)
        assert pool.size,rule
        best=max(round(float(score[i]),dec) for i in pool)
        ties=[i for i in pool if round(float(score[i]),dec)==best]
        s=min(ties,key=lambda i:z[i])
        chosen[s]=chosen.get(s,'')+rule
        choices.append(dict(rule=rule,pool=len(pool),best=best,tied='|'.join(str(ids[i]) for i in ties),winner=ids[s]))
    a,b=N[:,0],N[:,1]
    mag=np.minimum(abs(a),abs(b))
    same=(mag>=1000)&(a*b>0)
    highest('peak_beta_C06',a<0,-a/P,12)
    highest('opposite_C06_C11',(mag>=1000)&(a*b<0),mag,6)
    for k in kinds:
        if all(kind[i]!=k for i in chosen):
            highest('same_C06_C11_'+k,same&(kind==k),mag,6)
    if not any(same[i] for i in chosen):highest('same_C06_C11_any',same,mag,6)
    assert 3<=len(chosen)<=4 and set(kind[list(chosen)])==set(kinds)
    return chosen,choices
loads=('C06','C11','WX','WmX')
kinds=('upper_chord','lower_chord','web')
def main():
    global ids
    start=time.perf_counter()
    src={p:p.read_bytes() for p in allow}
    rec['sources']={short(p):sha(b) for p,b in src.items()}
    for p,h in allow.items():
        if h:assert h==sha(src[p]),p
    g=json.loads(src[DEV/'catalog.json'])[tag]
    assert g['role']=='dev' and g['tag']==tag and g['family']=='C2' and g['scale']=='S1'
    for what,field in [('main_x','inputs_sha'),('main_y','labels_sha')]:
        assert g[field]==allow[dest/(what+'.npz')]
    prefix=['H__reconstructed_combo__C06','H__reconstructed_combo__C11','H__basis__W+X','H__basis__W-X','H__direct_combo__C06']
    base=['D','Lr','W+X','W-X']
    fkeys=['H__basis__'+k+'_F' for k in base]
    keys='xyz_m connectivity node_ids member_ids member_role fixed free area_m2 E_Pa density_kg_m3 length_m nu outer_diameter_m wall_m'.split()
    with np.load(io.BytesIO(src[dest/'main_x.npz']),allow_pickle=False) as a:
        x={k:a[k] for k in keys+fkeys+[n+'_F' for n in prefix if n+'_F' not in fkeys]}
    # Targets are not opened until after solving and selecting. No non-healthy slot is decoded.
    coef={r['case']:r for r in csv.DictReader(io.StringIO(src[BASE/'coefficients.csv'].decode('utf-8-sig')))}
    W=np.array([[float(coef[k][b]) for b in base] for k in loads[:2]]+[[0,0,1,0],[0,0,0,1]])
    assert W.tolist()==[[1,.75,.45,0],[1,.75,0,.45],[0,0,1,0],[0,0,0,1]]
    assert all(float(coef[k][b])==0 for k in loads[:2] for b in ['W+Y','W-Y','S_half','S_full'])
    F=np.stack([x[k].ravel() for k in fkeys],axis=1)@W.T
    xyz=x['xyz_m']
    conn=x['connectivity']
    ids=x['member_ids']
    nodes=x['node_ids']
    kind=x['member_role']
    assert tuple(int((kind==k).sum()) for k in kinds)==(97,71,168)
    assert xyz.shape==(98,3) and len(set(map(tuple,xyz)))==len(set(nodes))==98
    assert conn.shape==(336,2) and len(set(ids))==336 and conn.min()==0 and conn.max()==97
    fix,free=x['fixed'],x['free']
    assert len(fix)==34 and len(free)==260 and sorted([*fix,*free])==list(range(294))
    D,t=x['outer_diameter_m'],x['wall_m']
    E,rho=x['E_Pa'],x['density_kg_m3']
    A=np.pi*(D**2-(D-2*t)**2)/4
    I=np.pi*(D**4-(D-2*t)**4)/64
    L=np.linalg.norm(xyz[conn[:,1]]-xyz[conn[:,0]],axis=1)
    assert np.all((D>2*t)&(t>0)&(E>0)&(rho>0)&(L>0))
    assert peak(A-x['area_m2'])<1e-14 and peak(L-x['length_m'])<1e-12
    P=np.pi**2*E*I/L**2
    c=np.array([sorted(pair,key=lambda j:tuple(xyz[j])) for pair in conn])
    z=[tuple(xyz[pair].ravel()) for pair in c]
    assert len(set(z))==336
    rec['load_prepare_ms']=1000*(time.perf_counter()-start)
    def solve(order,ends):
        # Independent elementwise 6x6 stiffness assembly, dense constrained solve for four right-hand sides.
        K=np.zeros((294,294))
        for i in order:
            a,b=ends[i]
            tangent=(xyz[b]-xyz[a])/L[i]
            v=np.r_[-tangent,tangent]
            d=np.r_[3*a:3*a+3,3*b:3*b+3]
            K[np.ix_(d,d)]+=E[i]*A[i]/L[i]*np.outer(v,v)
        u=np.zeros_like(F)
        k=K[np.ix_(free,free)]
        np.linalg.cholesky(k)
        u[free]=np.linalg.solve(k,F[free])
        r=K@u-F
        v=u.reshape((98,3,4))
        a,b=ends.T
        n=E[:,None]*A[:,None]*np.einsum('ij,ijk->ik',xyz[b]-xyz[a],v[b]-v[a])/L[:,None]**2
        return u,r,n
    start=time.perf_counter()
    u,r,N=solve(range(336),c)
    rec['four_rhs_ms']=1000*(time.perf_counter()-start)
    chosen,choices=select(z,N,P,kind)
    start=time.perf_counter()
    u2,r2,N2=solve(range(335,-1,-1),c[:,::-1])
    rec['reorder_ms']=1000*(time.perf_counter()-start)
    assert select(z,N2,P,kind)==(chosen,choices)
    assert peak(u-u2)<1e-11 and peak(r-r2)<1e-5 and peak(N-N2)<1e-5
    assert list(reversals(N,kind))==list(reversals(N2,kind))
    checks=[]
    with np.load(io.BytesIO(src[dest/'main_y.npz']),allow_pickle=False) as y:
        for j,k in enumerate(prefix):
            i=j%4
            total=F[:,i].copy()
            total[fix]+=r[fix,i]
            total=total.reshape(98,3)
            row=dict(case=k,n=336,force_N=peak(F[:,i]-x[k+'_F'].ravel()),
                     displacement_m=peak(u[free,i]-y[k+'_u']),axial_N=peak(N[:,i]-y[k+'_N']),
                     reaction_N=peak(r[fix,i]-y[k+'_R']),free_residual_N=peak(r[free,i]),
                     balance_N=peak(total.sum(axis=0)),moment_Nm=peak(np.cross(xyz,total).sum(axis=0)),
                     reordered_u_m=peak(u[:,i]-u2[:,i]),reordered_R_N=peak(r[fix,i]-r2[fix,i]),
                     reordered_N=peak(N[:,i]-N2[:,i]))
            assert row['displacement_m']<1e-11 and max(list(row.values())[2:])<1e-5,row
            checks.append(row)
    groups=list(all_stats(N,P,kind))
    pairs=list(reversals(N,kind))
    assert [q['reverse'] for q in pairs[:6]]==[90,16,277,64,4,252]
    assert all(q['n']==q['weak']+q['enough_same']+q['reverse'] for q in pairs)
    def support(j):return ''.join(k for d,k in enumerate('XYZ') if 3*j+d in fix) or 'free'
    endpoints=[dict(node=nodes[j],x=xx,y=yy,z=zz,fixed=support(j)) for j,(xx,yy,zz) in enumerate(xyz)]
    members=[]
    for i,(a,b) in enumerate(c):
        row=dict(member=ids[i],kind=kind[i],x1=xyz[a,0],y1=xyz[a,1],z1=xyz[a,2],
                 x2=xyz[b,0],y2=xyz[b,1],z2=xyz[b,2],L=L[i],D=D[i],t=t[i],E=E[i],rho=rho[i],
                 nu=x['nu'][i],A=A[i],I=I[i],Pcr=P[i])
        row.update({'N_'+name:N[i,j] for j,name in enumerate(loads)})
        row.update(node1=nodes[a],node2=nodes[b],fixed1=support(a),fixed2=support(b),tag=tag,parent=g['parent'],selection=chosen.get(i,''))
        row.update({'beta_'+name:(-N[i,j]/P[i] if N[i,j]<0 else '') for j,name in enumerate(loads)})
        row.update(mass_straight_kg=rho[i]*A[i]*L[i],slenderness=L[i]/np.sqrt(I[i]/A[i]))
        members.append(row)
    specs=[members[i] for i in chosen]
    summary=dict(tag=tag,parent=g['parent'],geometry=g['geometry_id'],nodes=98,members=336,fixed_dof=34,free_dof=260,
        first_pass_loads=list(loads),coefficients=W.tolist(),basis=base,cases=1344,checks_with_direct_C06=1680,
        check_max={k:max(r[k] for r in checks) for k in list(checks[0])[2:]},
        area_max_abs_m2=peak(A-x['area_m2']),length_max_abs_m=peak(L-x['length_m']),
        C06=groups[0],selected=[str(r['member']) for r in specs],
        all_selected_both_ends_translation_free=all(r['fixed1']==r['fixed2']=='free' for r in specs),
        order_flip_selection_identical=True,order_flip_reversals_identical=True)
    results={'summary.json':jbytes(summary)}
    for name,rows in dict(members=members,specimens=specs,groups=groups,choices=choices,checks=checks,reversals=pairs,endpoints=endpoints).items():
        results[name+'.csv']=tab(rows)
    assert all(sha(p.read_bytes())==sha(b) for p,b in src.items())
    assert {HERE/n for n in results}==outputs
    for n,b in results.items():put(HERE/n,b)
    rec['outputs']={n:sha(b) for n,b in results.items()}
    print(summary)
start=time.perf_counter()
rec=dict(start=stamp.isoformat(),argv=[sys.executable,'-I','-B']+sys.argv,python=sys.version,numpy=np.__version__,
         platform=platform.platform(),cpu=platform.processor(),seed=None,ok=False)
try:
    rec['initial_threads']=pools()
    main()
    rec['final_threads']=pools()
    assert not any(e[-1]==0 for e in events)
    rec['ok']=True
except BaseException:
    rec['exception']=traceback.format_exc()
    raise
finally:
    rec.update(seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset,
               blocked=sum(e[-1]==0 for e in events),access=events[:])
    put(log/'prepare.py.txt',(HERE/'prepare.py').read_bytes())
    put(log/'session.json',jbytes(rec))
    print('source/logs/'+log.name+'/session.json')
