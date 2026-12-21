"""06.2. FP64 signed potential, no equilibrium penalty. Never write into 06.1."""
from pathlib import Path
import sys,time
P=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path[:0]=[str(P.parent/'hard_B'),str(P.parent)]
import hard06 as h
from hard06 import b,np,norm,sha,ROOT,ST,A,D,B,read,js,table,dump,save,seeds,Q,floors,inner,templates,WIDS
import engine03
from concurrent.futures import ProcessPoolExecutor

LREF=45.0
FLOOR_J=1.e-12
GRID=(0.,.001,.01,.1)
HIST='6e6dd65ef60af3c785fc41747bed4bd78df2aa74cba65f32fcaae94e59dedd55'
def roster():
    rows=read(D/'scale_split.csv')
    assert len(rows)==130 and [r['S_tag'] for r in rows]==b.tr
    reg=[r for r in rows if r['S_pilot25']=='1']
    tags=[r['S_tag'] for r in reg]
    assert len(set(tags))==25 and tags==b.tr[:25] and sum(r['pilot25']=='1' for r in rows)==12
    assert all(int(r['position'])==i and r['state']=='H' for i,r in enumerate(rows))
    return reg,tags

def preflight():
    assert sha(ROOT/'manifest_B.csv')==HIST
    assert sha(ROOT/'manifest_A.csv')==js(B/'plan_b.json')['A_manifest']
    for row in read('manifest_B.csv'):
        p=ROOT/row['path']
        if p==ROOT/'RESULTS.md':
            assert b.hashlib.sha256(p.read_bytes()[:int(row['bytes'])]).hexdigest()==row['sha256']
        else:assert sha(p)==row['sha256'],p
    for name,digest in js('plan.json')['input_sha'].items():assert sha(ROOT/name)==digest
    assert js(B/'gate_b.json')['passed'] and js('audit_A.json')['eligible_B']
    assert js(D/'D.json')['preferred_06']=='S'
    assert js(B/'evaluation/checked.json')['failures']==[]
    assert len(read('physics_pairs.csv'))==1980
    runs=read(B/'runs.csv')
    assert [int(a['seed']) for a in runs]==list(seeds)
    initials=read(B/'initial.csv')
    for r,i in zip(runs,initials):
        s=int(r['seed'])
        assert r['lambda_']=='0' and r['steps']=='20000' and r['index0']=='199'
        assert b.digest(h.order(s))==i['Hplus_index']
        assert all(b.digest(w)==i[f'w{j}'] for j,w in zip(WIDS,h.start(s)))
    h.heads()
    reg,tags=roster()
    slots=read(A/'healthy_slots.csv')
    assert len(slots)==6500
    for i,t in enumerate(tags):
        assert slots[i*50:i*50+50]==read(A/'slots'/f'{t}.csv')
        assert all(r['tag']==t and r['parent']==reg[i]['S_parent'] for r in slots[i*50:i*50+50])
    H,I=engine03.order(25,11,1000,tags)
    assert b.digest(I)=='7970904d17bdd96f346658745f8712f39d6d0f011e81642b52c2e3eb6b0b0d1e'
    count=np.bincount(I.ravel(),minlength=1250).reshape(25,50)
    assert sorted(count.ravel())==[12]*250+[13]*1000
    legacy=b.read(b.OLD/'cache/tags.json')
    old=np.load(b.OLD/'orders/25_11.npy',allow_pickle=False)[1,:1000]
    assert np.array_equal(np.array(legacy)[old//50],np.array(tags)[I//50]) and np.array_equal(old%50,I%50)
    table(P/'pilot_roster.csv',[dict(pilot_position=i,old_position=legacy.index(t),**{k:reg[i][k] for k in
            ('position','S_tag','S_parent','S_pilot25','pilot25','S_family','S_scale')},
            slots=50,seen=int(count[i].sum())) for i,t in enumerate(tags)])
    b.pack(P/'pilot_order.npz',tags=np.array(tags),Hplus_index=I,count=count,old_index=old)
    plan=dict(task='06.2',distribution='S',state='H',model='B11 H+ displacement',initial=list(WIDS),
       optimizer='Adam lr=0.001, betas=(0.9,0.999), eps=1e-8, fresh per run',batch=16,
       lambda_grid=GRID,pilot_steps=1000,pilot_seed=11,formal_steps=20000,seeds=seeds,
       pilot='03.probe03: order(25,11,1000,S_pilot25)[1]',positions=I.size,
       Hplus_sha=b.digest(I),distinct_from_130=int((I!=h.order(11)[:1000]).sum()),
       pilot_roster_sha=sha(P/'pilot_roster.csv'),pilot_order_sha=sha(P/'pilot_order.npz'),
       selection='smallest unpenalized 0.5*(template E + inner E) on 612 valid keys at step 1000 among nonzero lambdas, tie smaller',
       endpoint='fixed step 20000, ID_inner, compare with 06.1B and direct independently by D',
       Lr_m=LREF,length_reason='common span reference in stage_2/03/ops.py, L/45-1',
       denominator='max(||Ff||^2*Lr/mean(E*A),floor_J)',floor_J=FLOOR_J,loss='L0+lambda*mean(Pi/den), signed',
       balance_penalty=False,manifest_B=HIST,source=sha(P/'potential.py'),probe=sha(A/'probe03.py'),
       python=sys.version,numpy=np.__version__)
    dump(P/'plan.json',plan)
    return tags

def potential_stats(x,F,Ufe):
    # N basis on the two blocks. A_n^T diag(1/k) A_n is Kff, with the two cross blocks retained.
    k,An,_,K=h.mechanics(x)
    G=b.graph(x)
    V=G['U']
    L=b.features(x,F)[0]
    f=x['free']
    ff=F[:,f]
    n=len(ff)
    ea=np.mean(x['E_Pa']*x['area_m2'])
    raw=np.sum(ff**2,axis=1)*LREF/ea
    den=np.maximum(raw,FLOOR_J)
    N=An@V
    NL=(An@L.transpose(1,0,2).reshape(len(f),-1)).reshape(-1,n,16).transpose(1,0,2)
    M=np.empty((n,70,70))
    M[:,:54,:54]=N.T@(N/k[:,None])
    M[:,54:,:54]=NL.transpose(0,2,1)@(N/k[:,None])
    M[:,:54,54:]=M[:,54:,:54].transpose(0,2,1)
    M[:,54:,54:]=NL.transpose(0,2,1)@(NL/k[None,:,None])
    M=(M+M.transpose(0,2,1))*.5
    r=np.concatenate([ff@V,np.einsum('ni,nij->nj',ff,L)],axis=1)
    Kfe=(K@Ufe.T).T
    defect=norm(Kfe-ff,axis=1)/np.maximum(norm(ff,axis=1),1e-12)
    assert max(defect)<1.e-10
    exact=-.5*np.sum(Ufe*ff,axis=1)
    assert np.all(exact<=0.) and np.all(den>0)
    return dict(K=M,force=r,den=den,exact=exact),dict(mean_EA_N=ea,max_FE_residual=max(defect),
        min_den_J=min(den),max_den_J=max(den),floor_hits=np.count_nonzero(raw<=FLOOR_J))

def path(t):return P/'stats'/f'{t}.npz'

def cache_one(t):
    x,F,Y=h.fetch(t)
    assert t in b.tr and len(F)==50
    r=read(B/'cache_checks.csv')[b.tr.index(t)]
    assert r['tag']==t and r['F_sha']==b.digest(F) and r['u_sha']==b.digest(Y['u'])
    assert r['stats_sha']==sha(h.cache_path(t))
    energy,checks=potential_stats(x,F,Y['u'])
    assert all(np.isfinite(v).all() for v in energy.values())
    b.pack(path(t),**energy)
    return dict(tag=t,slots=len(F),supervised_sha=r['stats_sha'],energy_sha=sha(path(t)),**checks)

def cache(stage):
    tags=roster()[1] if stage=='pilot' else b.tr
    start=time.perf_counter()
    known=[] if stage=='pilot' else read(P/'cache_pilot.csv')
    assert all(r['tag']==t and r['energy_sha']==sha(path(t)) for t,r in zip(tags,known))
    receipt=P/f'cache_{stage}.csv'
    if receipt.exists():
        rows=read(receipt)
        assert [r['tag'] for r in rows]==tags and all(r['energy_sha']==sha(path(r['tag'])) for r in rows)
        return
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=known+list(pool.map(cache_one,tags[len(known):]))
    table(receipt,rows)
    dump(P/f'cache_{stage}.json',dict(new=len(tags)-len(known),reused=len(known),
        wall_s=time.perf_counter()-start,digest=sha(receipt)))
    print(stage,len(tags),'energy stats ready',flush=True)

def assemble(tags):
    e={}
    for i,t in enumerate(tags):
        for k,v in b.load(path(t)).items():
            if i==0:e[k]=np.empty((len(tags)*50,*v.shape[1:]))
            e[k][i*50:i*50+50]=v
    return e

def potential(W,Z,T,I):
    z,g=Z['z'][I],Z['g'][I]
    a,(hidden,y,t,th,gates,gain)=h.coeff(W,z,g)
    Ma=np.einsum('bij,bj->bi',T['K'][I],a)
    r,d=T['force'][I],T['den'][I]
    pi=np.sum((.5*Ma-r)*a,axis=1)
    da=(Ma-r)/(d[:,None]*len(I))
    dh=da[:,:54]@W[2].T
    gate_adj=(da[:,54:]*W[4]*gain)[:,None,:]/gates*.5*(1-th*th)
    grad=[z.T@(dh*(1+t)),g.T@(dh*y*(1-t*t)),hidden.T@da[:,:54],
          g.T@gate_adj.reshape(len(I),-1),(da[:,54:]*gain).sum(0)]
    return np.mean(pi/d),grad,pi

def magnitude(arr):return np.sqrt(sum(np.sum(x*x) for x in arr))
def combined(W,Z,T,I,weight):
    L0,g0=h.loss(W,Z,I)
    val,gradient,pi=potential(W,Z,T,I)
    total=L0+weight*val
    grad=[a+weight*v for a,v in zip(g0,gradient)]
    info=np.array([L0,pi.mean(),val,total,((pi-T['exact'][I])/T['den'][I]).mean(),
                   magnitude(g0),magnitude(gradient),magnitude(grad)])
    if not np.isfinite(info).all():raise FloatingPointError('non-finite objective or adjoint')
    return grad,info

if __name__=='__main__':
    tags=preflight()
    print('locked S pilot',len(tags))
    cache('pilot')

