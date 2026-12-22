"""T04-A numerical modal simulator. No solver or historical module imports from the project."""
import csv, io, json, hashlib, os, platform, sys, time, traceback
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['MKL_DYNAMIC']='FALSE'
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu,eigsh
from scipy.linalg import subspace_angles
from scipy.optimize import linear_sum_assignment
import psutil, scipy, threadpoolctl

D=Path(__file__).resolve().parent
S=D.parents[1]
ROOT=S.parents[1]
A=S/'T03-A'
B=S/'T03-B'
W=S/'T02-A'/'modal'
G=[str(i) for i in range(25,55)]
config={D/'protocol.md':'047229ec1ab36921ef64186e7a07519baf045021e467daadc05bbb9489971d3c',
 D.parent/'plan.md':'8a079cc7360f59632f68f64f0345bf525eedcab5df15a4ee9837f167e2e4d0e2',
 D.parent/'config.json':'56ad5ac502b47c8d704b79fbb401857c1fa43724c9f60ea28306838a18b66158',
 A/'manifest.csv':'b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7',
 B/'split.csv':'f30f246659a094ad54752271d1c9a52bcb35da3bcb74adec011a64ac68a74d7f',
 W/'states.csv':'6edd9c1bce7c8c964c0865e157c93942050a75249ec63e63265c6fa235cdd47c',
 W/'modes.csv':'652149fd411845ea20ef207f403976016eb8686da965f25501d7ffd1fe5f9543'}
permitted=set(config)|{D/'generate.py',A/'private/cases.csv',A/'layout.csv'}|{A/f'registry/{g}.npz' for g in G}
inputs={}; outputs={}; events=[]
tables=defaultdict(list)
timer=time.perf_counter
norm=np.linalg.norm
stamp=lambda:datetime.now().astimezone().isoformat(timespec='milliseconds')
def guard(event,args):
    if event not in ('open','os.mkdir') or not isinstance(args[0],(str,bytes,os.PathLike)): return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT): return
    write=event=='os.mkdir' or bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
    ok=(p in permitted and not write) or (p.is_relative_to(D) and p not in permitted)
    events.append(dict(time=stamp(),event=event,file=p.relative_to(ROOT).as_posix(),write=int(write),allowed=int(ok)))
    if not ok: raise PermissionError(p)
def sha(buf):return hashlib.sha256(buf).hexdigest()
def read(p):
    raw=p.read_bytes(); h=sha(raw)
    if p in config and h!=config[p]:raise ValueError(('source hash',str(p),h))
    inputs[p.relative_to(S).as_posix()]=h
    return raw
def rows(p):return list(csv.DictReader(read(p).decode('utf-8-sig').splitlines()))
def encoded(a,empty=''):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,list(a[0]) if a else empty.split(),lineterminator='\n')
    w.writeheader();w.writerows(a)
    return s.getvalue().encode('utf-8-sig')
def store(name,buf):
    p=D/name
    if p.exists():
        if sha(p.read_bytes())!=sha(buf):raise RuntimeError(('frozen output differs',name))
    else:
        with p.open('xb') as f:f.write(buf)
    outputs[name]=sha(buf)
def threads():
    arr=threadpoolctl.threadpool_info()
    assert arr and all(x['num_threads']==1 for x in arr)
    return arr
def check(g,test,key,ok,metric):
    if not ok:tables['flags'].append(dict(g=g,test=test,key=key,value=float(metric)))
def rand(*seed):return np.random.default_rng([404061,*map(int,seed)])
def pack_graph(g,meta,layout):
    with np.load(io.BytesIO(read(A/f'registry/{g}.npz')),allow_pickle=False) as z:
        names,roles=z['member_ids'],z['member_role']
        xy,ij=z['xyz_m'],z['connectivity']
        nodes=z['node_ids']
        free,fixed,pick=z['free'],z['fixed'],z['pick']
        E,area,rho,L=(z[k] for k in ('E_Pa','area_m2','density_kg_m3','length_m'))
        mass=z['ball_mass_kg']+z['other_mass_kg']
    n=len(xy); m=len(ij); p=len(pick)
    assert len(set(names))==m==int(meta['members']) and p==int(meta['p']) and p>=8
    assert np.array_equal(np.sort(np.r_[free,fixed]),np.arange(3*n))
    assert np.array_equal([int(r['rank']) for r in layout],np.arange(1,p+1))
    assert np.array_equal([r['node'] for r in layout],nodes[pick])
    assert np.array_equal([int(r['dof']) for r in layout],3*pick+2)
    zd=np.searchsorted(free,3*pick+2)
    assert np.array_equal(free[zd],3*pick+2)
    i,j=ij.T; delta=xy[j]-xy[i]
    assert max(abs(norm(delta,axis=1)-L))<1.e-11
    u=delta/L[:,None]
    cols=(ij[:,:,None]*3+np.arange(3)).reshape(-1)
    b=sp.csr_matrix((np.c_[-u,u].ravel(),cols,np.arange(0,6*m+1,6)),shape=(m,3*n))[:,free]
    k=area*E/L
    mm=L*rho*area
    F=sp.coo_matrix((np.r_[mm/3,mm/3,mm/6,mm/6],(np.r_[i,j,i,j],np.r_[i,j,j,i])),shape=(n,n))
    full=sp.kron(F+sp.diags(mass),sp.eye(3),format='csr')
    rigid=np.tile(np.eye(3),(n,1))
    total=mass.sum()+mm.sum()
    terr=np.max(abs(rigid.T@(full@rigid)-total*np.eye(3)))/total
    assert terr<=1.e-12 and min(mm)>0
    M=full[free][:,free].tocsc()
    return SimpleNamespace(g=g,p=p,m=m,b=b,k=k,M=M,names=names,roles=roles,free=free,nodes=nodes,
                        pick=pick,zd=zd,total=total,terr=terr,start=rand(g,10).normal(size=len(free)))
def solve(a,indices=(),rates=()):
    k=a.k.copy()
    for i,d in zip(indices,rates):
        k[i]*=1-d
    K=(a.b.T@sp.diags(k)@a.b).tocsc()
    K=((K+K.T)*.5).tocsc()
    w,v=eigsh(K,k=9,M=a.M,sigma=0.,which='LM',ncv=36,tol=1.e-13,v0=a.start.copy(),maxiter=3000)
    assert (w>0).all() and (np.diff(w)>=0).all()
    f=np.sqrt(w)/(2*np.pi)
    kv=K@v;mv=a.M@v
    res=np.max(norm(kv-mv*w,axis=0)/(norm(kv,axis=0)+norm(mv*w,axis=0)))
    orth=np.max(abs(v.T@mv-np.eye(len(w))))
    z=v[a.zd];mag=norm(z,axis=0)
    y=z/np.where(mag<=1e-14,1,mag)
    sg=np.where(y[np.argmax(abs(y),axis=0),np.arange(9)]<0,-1.,1.)
    y*=sg;v*=sg
    gap=np.diff(f)/f[1:]
    lim=np.minimum(np.r_[np.inf,gap],np.r_[gap,np.inf])
    return SimpleNamespace(K=K,f=f,v=v,y=y,mag=mag,gap=gap,lim=lim,orth=orth,res=res,w=w)
def assign(y0,y):
    inner=y0.T@y
    mac=inner**2
    row,j=linear_sum_assignment(-mac)
    assert np.array_equal(row,np.arange(8))
    sg=np.where(inner[row,j]<0,-1.,1.)
    val=mac[row,j]
    mac[row,j]=-np.inf
    return j,sg,val,val-mac.max(axis=1)
def pairs(h,r):
    ix,sg,mac,margin=assign(h.y[:,:8],r.y[:,:8])
    ok=(h.lim[:8]>=.001)&(r.lim[ix]>=.001)&(h.mag[:8]>1e-14)&(r.mag[ix]>1e-14)&(mac>=.5)&(margin>.05)
    return SimpleNamespace(ix=ix,sg=sg,mac=mac,margin=margin,ok=ok[:6],
        df=r.f[ix[:6]]-h.f[:6],dy=r.y[:,ix[:6]]*sg[:6]-h.y[:,:6])
def cluster_audit(g,row,h,c,b):
    for side,q in [('base',h),('current',c)]:
        for inds in np.split(np.arange(9),np.flatnonzero(q.gap>=.001)+1):
            if len(inds)<2:continue
            angular=None
            if inds[-1]<8:
                lhs,rhs=(h.y[:,inds],c.y[:,b.ix[inds]]) if side=='base' else (h.y[:,np.argsort(b.ix)[inds]],c.y[:,inds])
                angles=subspace_angles(lhs,rhs)
                if len(angles)==len(inds):angular=float(np.degrees(max(angles)))
            tables['clusters'].append(dict(g=g,row=row,side=side,orders='|'.join(str(i+1) for i in inds),
                                        maximum_angle_deg=angular if angular is not None else 'rank_or_edge'))
def derivatives(a,h):
    # Solve [K-lambda M, Mv; v'M, 0] [W; nu] = [P';0] by exact scalar elimination.
    n=len(a.free)
    Z=np.zeros((n,a.p));Z[a.zd,np.arange(a.p)]=1.
    ft=np.zeros((a.m,6));st=np.zeros((a.m,6,a.p))
    energy=(a.b@h.v[:,:6])**2*a.k[:,None]/h.w[:6]
    assert np.max(abs(energy.sum(0)-1))<1.e-8
    for t in range(6):
        if h.lim[t]<.001 or h.mag[t]<=1e-14:continue
        v=h.v[:,t];r=a.M@v; k=a.k*(a.b@v);y=h.y[:,t]
        ft[:,t]=-h.f[t]*energy[:,t]/2
        L=h.K-a.M*h.w[t]; keep=np.arange(n)!=np.argmax(abs(v))
        rhs=Z-np.outer(r,v[a.zd])/(v@r)
        lu=splu(L[keep][:,keep].tocsc(),permc_spec='MMD_AT_PLUS_A')
        W=np.zeros_like(Z)
        W[keep]=lu.solve(rhs[keep])
        W-=np.outer(v,r@W)/(v@r)
        residue=np.max(norm(L@W-rhs,axis=0)/np.maximum(norm(rhs,axis=0),1e-16))
        raw=(a.b@W)*k[:,None]
        st[:,t]=(raw-np.outer(raw@y,y))/h.mag[t]
        tangent=np.max(abs(st[:,t]@y))
        check(a.g,'adjoint',t+1,residue<1.e-7,residue)
        check(a.g,'tangent',t+1,tangent<1.e-9,tangent)
        tables['adjoint'].append(dict(g=a.g,mode=t+1,residual=residue,tangent=tangent,minimum_Hz_per_loss=ft[:,t].min()))
    return ft,st,energy
def control(a,h):
    p=rand(a.g,20).permutation(8)
    signs=rand(a.g,21).choice([-1,1],8)
    j,sg,_,_=assign(h.y[:,:8],h.y[:,p]*signs)
    reliable=pairs(h,h).ok
    assert np.array_equal(p[j[:6]][reliable],np.arange(6)[reliable])
    assert np.array_equal((signs[j[:6]]*sg[:6])[reliable],np.ones(sum(reliable)))
    X=np.eye(4)[:,:2];Y=X@np.array([[0.,-1],[1,0]])
    assert max(subspace_angles(X,Y))<1e-12 and max(subspace_angles(X,np.eye(4)[:,1:3]))>1
    if a.g=='35':
        fs=np.array([float(r['Hz']) for r in rows(W/'states.csv') if r['key']=='H'])
        fdata=[r for r in rows(W/'modes.csv') if r['key']=='H']
        by_name={(int(r['order']),r['node']):float(r['oriented_unit_Z']) for r in fdata}
        assert len(fs)>=6
        tol=np.max(abs(fs[:6]/h.f[:6]-1))
        independent=np.array([[by_name[k+1,a.nodes[q]] for k in range(6)] for q in a.pick])
        independent/=norm(independent,axis=0)
        dot=np.sum(independent*h.y[:,:6],axis=0)**2
        assert tol<1.e-8 and np.min(dot)>1.-1.e-9
        tables['benchmark'].append(dict(g=a.g,root_count=6,Hz_max_relative=tol,min_MAC=dot.min()))
    return reliable.sum()
def witness(a,h,ft,st,energy):
    for role in sorted(set(a.roles)):
        eligible=np.flatnonzero(a.roles==role)
        i=eligible[np.argmax(energy.sum(1)[eligible])]
        df=[];dy=[];ok=[]
        for step in [5.e-4,1.e-3,2.e-3]:
            r=solve(a,[i],[step])
            q=pairs(h,r)
            check(a.g,'witness_root',f'{i}/{step}',max(r.res,r.orth)<1e-9,max(r.res,r.orth))
            df.append(q.df);dy.append(q.dy.T);ok.append(q.ok)
        def diff(x,y,e):
            fine=(4*x[0]-x[1])/.001
            coarse=(4*x[1]-x[2])/.002
            rich=(4*fine-coarse)/3
            measure=lambda v:abs(v) if v.ndim==1 else norm(v,axis=1)
            return measure(fine-y),measure(coarse-y),measure(rich-y),1e-5*measure(y)+e
        freq=diff(df,ft[i],1e-7);shape=diff(dy,st[i],1.e-7)
        for t in range(6):
            rec=dict(g=a.g,role=role,member=a.names[i],mode=t+1,reliable=int(all(v[t] for v in ok)))
            for label,values in [('freq',freq),('shape',shape)]:
                fine,coarse,rich,tol=(v[t] for v in values)
                rec.update({label+'_fine_abs':fine,label+'_coarse_abs':coarse,label+'_rich_abs':rich,label+'_tol':tol})
                if rec['reliable']:
                    check(a.g,label+'_fine',f'{a.names[i]}/{t+1}',fine<=tol,fine/tol)
                    check(a.g,label+'_rich',f'{a.names[i]}/{t+1}',rich<=tol,rich/tol)
            tables['witness'].append(rec)

def noise(g,stream,channel,shape):
    return (rand(g,stream,channel,1).standard_normal(shape)-rand(g,stream,channel,0).standard_normal(shape))/np.sqrt(2.)

def simulate(g,meta,layout,states):
    ts=timer()
    a=pack_graph(g,meta,layout)
    h=solve(a)
    reliable=control(a,h)
    check(g,'root','H',max(h.orth,h.res)<=1.e-9,max(h.orth,h.res))
    prep=timer()-ts
    ts=timer()
    ft,st,energy=derivatives(a,h)
    jac=timer()-ts
    ts=timer()
    witness(a,h,ft,st,energy)
    witness_s=timer()-ts
    scale_f=.001*h.f[:6]*np.sqrt(2.)
    scale_y=.01*np.sqrt(2./a.p)
    ft/=scale_f;st/=scale_y
    yn=[];zn=[];valid=[];keys=[];ts=timer()
    assert len(states)==40 and len({s['group'] for s in states})==22
    for s in states:
        row=int(s['row']);keys.append(row)
        ids=[int(s[t]) for t in ('i','j') if int(s[t])>=0]
        rates=[float(s[t]) for t in ('d','d2') if float(s[t])>0]
        assert len(ids)==len(rates)=={'healthy':0,'single':1,'pair':2}[s['kind']]
        assert [a.names[i] for i in ids]==[s[k] for k in ('member','member2') if s[k]]
        assert s['fold']==meta['fold'] and s['tag']==meta['tag'] and s['effect']=='none'
        kind='primary' if s['kind']=='single' and float(s['d'])<.5 else 'strong' if s['kind']=='single' else s['kind']
        c=solve(a,ids,rates) if ids else h
        q=pairs(h,c)
        ix,sg,mac,margin=q.ix,q.sg,q.mac,q.margin
        cluster_audit(g,row,h,c,q)
        check(g,'root',row,max(c.res,c.orth)<=1.e-9,max(c.res,c.orth))
        up=np.max(c.f[:6]-h.f[:6])
        check(g,'monotonic',row,up<=1.e-8,up)
        for t,j in enumerate(ix[:6]):
            reasons=[]
            if h.lim[t]<.001:reasons.append('health_cluster')
            if c.lim[j]<.001:reasons.append('current_cluster')
            if h.mag[t]<=1e-14 or c.mag[j]<=1e-14:reasons.append('invisible')
            if mac[t]<.5:reasons.append('low_MAC')
            if margin[t]<=.05:reasons.append('ambiguous')
            assert q.ok[t]==(not reasons)
            tables['pairs'].append(dict(g=g,row=row,scope=kind,mode=t+1,assigned=j+1,health_hz=h.f[t],current_hz=c.f[j],
                hz_sigma=.001*h.f[t],shape_sigma=.01/np.sqrt(a.p),gap0=h.lim[t],gap1=c.lim[j],mag0=h.mag[t],mag1=c.mag[j],
                MAC=mac[t],sign=int(sg[t]),margin=margin[t],below_099=int(mac[t]<.99),valid=int(q.ok[t]),reason='|'.join(reasons)))
        clean_f=q.df/scale_f
        clean_z=q.dy.T/scale_y
        approximate_f=np.zeros_like(clean_f)
        approximate_z=np.zeros_like(clean_z)
        for i,d in zip(ids,rates):
            approximate_f+=d*ft[i];approximate_z+=d*st[i]
        assert np.isfinite(clean_f).all() and np.isfinite(clean_z).all()
        if not ids: assert norm(clean_f)==0. and norm(clean_z)<1.e-10
        stream=int(s['stream'])
        assert s['group']==g+'-dev-'+str(stream-100)
        yf=clean_f+noise(g,stream,1,(6,))
        yz=clean_z+noise(g,stream,2,(6,a.p))
        yf[~q.ok]=0;yz[~q.ok]=0
        yn.append(yf);zn.append(yz.ravel());valid.append(q.ok)
        tables['states'].append(dict(g=g,row=row,scope=kind,modes=int(sum(q.ok)),valid_freq=int(sum(q.ok)),valid_shape=int(sum(q.ok)*a.p),
            orth=c.orth,residual=c.res,ordered_max_Hz_delta=up,missed=int(not any(q.ok)),
            freq_whitened=norm(clean_f[q.ok]),shape_whitened=norm(clean_z[q.ok]),
            freq_linear_abs=norm((clean_f-approximate_f)[q.ok]),shape_linear_abs=norm((clean_z-approximate_z)[q.ok])))
    generate_s=timer()-ts
    keys=np.array(keys,dtype=int)
    assert np.array_equal(keys,np.unique(keys)) and not np.any(~np.isfinite(ft)) and not np.any(~np.isfinite(st))
    data=dict(row=keys,freq_y=np.array(yn),shape_y=np.array(zn),freq_T=ft,shape_T=st.reshape(a.m,-1),valid=np.array(valid))
    buf=io.BytesIO()
    np.savez(buf,**data)
    store(f'data/{g}.npz',buf.getvalue())
    all_valid=np.array(valid)
    tables['graphs'].append(dict(g=g,p=a.p,m=a.m,free=len(a.free),kg=a.total,mass_error=a.terr,base_visible=reliable,
        min_valid=all_valid.sum(1).min(),max_valid=all_valid.sum(1).max(),total_valid=all_valid.sum(),possible=240,healthy_solves=1,damage_solves=28,witness_solves=9))
    tables['timing'].append(dict(g=g,assembly_health_s=prep,adjoint_s=jac,witness_s=witness_s,states_s=generate_s,
                           peak_bytes=psutil.Process().memory_info().peak_wset))
    print(g,'modes',all_valid.sum(),'/240','flags',len(tables['flags']),flush=True)

def main():
    read(D/'generate.py');read(D/'protocol.md');read(D.parent/'plan.md');read(D.parent/'config.json')
    files={r['file']:r['sha256'] for r in rows(A/'manifest.csv')}
    for name in ['private/cases.csv','layout.csv']+[f'registry/{g}.npz' for g in G]:
        config[A/name]=files[name]
    split={r['g']:r for r in rows(B/'split.csv') if r['role']=='dev'}
    assert sorted(split)==G
    layout=rows(A/'layout.csv')
    cases=[s for s in rows(A/'private/cases.csv') if s['pool']=='dev' and s['noise']=='main']
    assert len(cases)==1200
    (D/'data').mkdir(exist_ok=True)
    (D/'audit').mkdir(exist_ok=True)
    for g in G:
        simulate(g,split[g],[s for s in layout if s['g']==g],[s for s in cases if s['g']==g])
    for name in ['states','pairs','clusters','graphs','witness','adjoint','benchmark','flags']:
        default='g row side orders maximum_angle_deg' if name=='clusters' else 'g test key value'
        store('audit/'+name+'.csv',encoded(tables[name],default))
    assert len(tables['states'])==1200 and len(tables['pairs'])==7200 and len(tables['witness'])==540
    return {key:len(val) for key,val in tables.items()}

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable assertions')
    start=timer()
    run=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
    d=D/'logs'/run
    d.mkdir(parents=True)
    sys.addaudithook(guard)
    meta=dict(start=stamp(),command=[sys.executable,'-I','-B','generate.py'],python=sys.version,platform=platform.platform(),
              processor=platform.processor(),numpy=np.__version__,scipy=scipy.__version__,before=threads(),inputs=inputs,outputs=outputs,ok=False)
    try:
        meta['counts']=main()
        meta['after']=threads()
        meta['ok']=True
    except BaseException:
        meta['error']=traceback.format_exc()
        raise
    finally:
        meta.update(seconds=timer()-start,ended=stamp(),peak_bytes=psutil.Process().memory_info().peak_wset)
        for p,content in [('timing.csv',encoded(tables['timing'],'g')),('source.py.txt',(D/'generate.py').read_bytes())]:
            (d/p).write_bytes(content)
            meta[p]=sha(content)
        stats=encoded(events)
        meta['events_sha256']=sha(stats)
        meta['events']=len(events);meta['blocked']=sum(1-r['allowed'] for r in events)
        (d/'events.csv').write_bytes(stats)
        (d/'receipt.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
        print('run',run,'success',meta['ok'],'s',round(meta['seconds'],3),flush=True)
