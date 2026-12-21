"""P1 independent equilibrium arm. Fixed hard recovery and supervised loss, no potential term."""
from pathlib import Path
import sys,time,hashlib
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path[:0]=[str(P.parent/'hard_B'),str(P.parent)]
import hard06 as h
from hard06 import b,np,norm,sha,ROOT,ST,A,D,B,read,js,table,dump,save,seeds,Q,floors,inner,templates,WIDS
from train_b import guard as old_guard
import engine03
E=ROOT/'energy_062'
GRID=(0.,.001,.01,.1)
FLOOR_N2=1e-24
OLD='32959c6a4aff7e01f2b7a3b9381731ee7dee7a8c4f51f084f281290bbfaa4288'
def roster():
    rows=read(D/'scale_split.csv')
    assert len(rows)==130 and [r['S_tag'] for r in rows]==b.tr
    reg=[r for r in rows if r['S_pilot25']=='1']
    tags=[r['S_tag'] for r in reg]
    assert len(set(tags))==25 and tags==b.tr[:25] and sum(r['pilot25']=='1' for r in rows)==12
    assert [r['S_tag'] for r in read(E/'pilot_roster.csv')]==tags
    assert all(int(r['position'])==i and r['state']=='H' for i,r in enumerate(rows))
    return reg,tags
def trigger():
    old_guard()
    assert sha(ROOT/'manifest_062.csv')==OLD
    for row in read('manifest_062.csv'):
        p=ROOT/row['path']
        if p==ROOT/'RESULTS.md':
            assert hashlib.sha256(p.read_bytes()[:int(row['bytes'])]).hexdigest()==row['sha256']
        else:assert sha(p)==row['sha256'],p
    assert js(D/'D.json')['preferred_06']=='S'
    assert js(E/'gate.json')['passed'] and js(E/'selection.json')['selected']==.001
    ref=E/'evaluation/physics_pairs.csv'
    assert sha(ref)==js(E/'evaluation/checked.json')['scores_sha']
    rows=read(ref)
    assert len(rows)==len({(r['tag'],r['key'],r['seed']) for r in rows})==1980
    assert all((r['step'],r['index0'],r['distribution'],r['slots'],r['state'],r['common'],r['new_fail'])==
                ('20000','199','S','H+','H','1','0') for r in rows)
    evidence=[]
    for group,n in [('ID_inner',216),('dev_template',1620),('large_inner',144)]:
        part=[r for r in rows if r['group']==group]
        assert len(part)==n
        for seed in [*seeds,'all']:
            rr=[r for r in part if seed=='all' or r['seed']==str(seed)]
            v=np.array([float(r['potential_equil']) for r in rr])
            assert np.isfinite(v).all() and len(rr)==(n if seed=='all' else n//3)
            evidence.append(dict(group=group,seed=seed,n=len(v),hard_mean=np.mean([float(r['hard_equil']) for r in rr]),
                 potential_min=min(v),potential_mean=v.mean(),potential_max=max(v),above_one=int(sum(v>1))))
    # Empirical witness in this archive, not an adjustable model selection threshold.
    assert evidence[3]['above_one']==216
    table(P/'trigger.csv',evidence)
    return evidence[3]
def prepare_plan():
    ev=trigger();print(ev,flush=True)
    tags=roster()[1]
    prior=js(E/'plan.json');I=b.load(E/'pilot_order.npz')['Hplus_index']
    assert np.array_equal(I,engine03.order(25,11,1000,tags)[1])
    assert b.digest(I)==prior['Hplus_sha'] and I.shape==(1000,16)
    assert list(GRID)==prior['lambda_grid']
    zero=js(E/'pilot/arm_0.json')
    assert zero['steps']==1000 and zero['valid']==612 and zero['status']=='ok' and zero['lambda_value']==0
    assert zero['init_sha']==b.digest(np.concatenate([a.ravel() for a in h.start(11)]))
    assert zero['order_sha']==b.digest(I)
    assert np.array_equal(b.load(E/'pilot/arm_0_trace.npz')['errors'].shape,[10,612,3]) or b.load(E/'pilot/arm_0_trace.npz')['errors'].shape==(10,18,34,3)
    starts=read(B/'initial.csv')
    for i,s in enumerate(seeds):
        assert starts[i]['Hplus_index']==b.digest(h.order(s)) and int(starts[i]['seed'])==s
        assert all(b.digest(a)==starts[i][f'w{j}'] for j,a in zip(WIDS,h.start(s)))
    plan=dict(task='06.2 P1 balance vs hard',distribution='S',state='H',slots='H+',initial=list(WIDS),
        lambda_grid=GRID,training_loss='L0 + lambda * mean(||Kff u - Ff||^2 / max(||Ff||^2, floor_N2))',
        floor_N2=FLOOR_N2,units='N^2 before scaling. Dimensionless total. Energy below for evaluation ONLY.',
        Lr_m=45.,floor_J=1e-12,potential_weight=0,optimizer=prior['optimizer'],batch=16,
        pilot_steps=1000,pilot_seed=11,pilot_graphs=25,pilot_positions=I.size,Hplus_sha=b.digest(I),
        formal_steps=20000,formal_graphs=130,seeds=seeds,formal_positions_per_seed=320000,
        selection=prior['selection'],endpoint='fixed step 20000 index 199; D on 18 parents ID_inner; large separately',
        trigger='All 216 ID_inner potential relative free residuals exceed 1',trigger_sha=sha(P/'trigger.csv'),
        pilot_zero='energy_062/pilot/arm_0',formal_zero='hard_B/runs/hard_{seed}',
        manifests={p:sha(ROOT/p) for p in ('manifest_A.csv','manifest_B.csv','manifest_062.csv','manifest_063.csv')},
        source=sha(__file__),python=sys.version,numpy=np.__version__,scipy=b.scipy.__version__)
    dump(P/'plan.json',plan)

def penalty_stats(x,F):
    # No target argument. U maps 70 coefficients to free displacement. B = Kff U.
    K=h.mechanics(x)[3];f=x['free'];ff=F[:,f];n=len(ff)
    V=b.graph(x)['U'];L=b.features(x,F)[0]
    assert V.shape==(len(f),54) and L.shape==(n,len(f),16)
    G=K@V
    J=(K@L.transpose(1,0,2).reshape(len(f),-1)).reshape(len(f),n,16).transpose(1,0,2)
    M=np.empty((n,70,70))
    M[:,:54,:54]=G.T@G
    M[:,54:,:54]=J.transpose(0,2,1)@G
    M[:,:54,54:]=M[:,54:,:54].transpose(0,2,1)
    M[:,54:,54:]=J.transpose(0,2,1)@J
    M=(M+M.transpose(0,2,1))*.5
    r=np.concatenate([ff@G,np.einsum('ni,nij->nj',ff,J)],axis=1)
    ff2=np.sum(ff*ff,axis=1);den=np.maximum(ff2,FLOOR_N2)
    return dict(M=M,r=r,den=den,ff2=ff2),dict(min_den_N2=min(den),max_den_N2=max(den),
            floor_hits=np.count_nonzero(ff2<=FLOOR_N2),cross_max=np.max(abs(M[:,54:,:54])))
def path(t):return P/'stats'/f'{t}.npz'
def cache_one(t):
    assert t in b.tr and b.train.keys(t) is not None
    x=b.train.inputs(t,b.keys)
    F=x.pop('F')
    row=read(B/'cache_checks.csv')[b.tr.index(t)]
    assert row['tag']==t and row['F_sha']==b.digest(F) and len(F)==50 and row['stats_sha']==sha(h.cache_path(t))
    T,proof=penalty_stats(x,F)
    assert all(np.isfinite(a).all() for a in T.values()) and proof['floor_hits']==0
    b.pack(path(t),**T)
    return dict(tag=t,slots=len(F),F_sha=b.digest(F),supervised_sha=row['stats_sha'],balance_sha=sha(path(t)),**proof)
def cache(stage):
    tags=roster()[1] if stage=='pilot' else b.tr
    t0=time.perf_counter()
    prior=[] if stage=='pilot' else read(P/'cache_pilot.csv')
    file=P/f'cache_{stage}.csv'
    if file.exists():prior=read(file)
    assert [r['tag'] for r in prior]==tags[:len(prior)]
    assert all(r['balance_sha']==sha(path(r['tag'])) for r in prior)
    if len(prior)==len(tags):return
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=prior+list(pool.map(cache_one,tags[len(prior):]))
    table(file,rows)
    dump(file.with_suffix('.json'),dict(wall_s=time.perf_counter()-t0,new=len(rows)-len(prior),
                                       reused=len(prior),digest=sha(file)))
    print(stage,len(rows),'balance statistics ready',flush=True)
def assemble(tags):
    arrays={}
    for i,t in enumerate(tags):
        for k,v in b.load(path(t)).items():
            if not i:arrays[k]=np.empty((len(tags)*50,*v.shape[1:]))
            arrays[k][i*50:i*50+50]=v
    return arrays
def penalty(W,Z,T,I):
    z,g=Z['z'][I],Z['g'][I]
    a,(hidden,y,t,th,gates,gain)=h.coeff(W,z,g)
    M_a=np.einsum('bij,bj->bi',T['M'][I],a)
    r,d=T['r'][I],T['den'][I]
    raw=((M_a-2*r)*a).sum(1)+T['ff2'][I]
    da=(M_a-r)*(2/len(I))/d[:,None]
    dh=da[:,:54]@W[2].T
    gate_adj=(da[:,54:]*W[4]*gain)[:,None,:]/gates*.5*(1-th*th)
    grad=[z.T@(dh*(1+t)),g.T@(dh*y*(1-t*t)),hidden.T@da[:,:54],
          g.T@gate_adj.reshape(len(I),-1),(da[:,54:]*gain).sum(0)]
    if np.any(raw/d < -1e-10):raise FloatingPointError('negative squared residual')
    return np.mean(raw/d),grad,raw
def magnitude(arr):return np.sqrt(sum(np.sum(x*x) for x in arr))
def combined(W,Z,T,I,weight):
    L0,g0=h.loss(W,Z,I)
    val,gradient,raw=penalty(W,Z,T,I)
    total=L0+weight*val
    grad=[a+weight*v for a,v in zip(g0,gradient)]
    info=np.array([L0,raw.mean(),val,total,magnitude(g0),magnitude(gradient),magnitude(grad)])
    if not np.isfinite(info).all():raise FloatingPointError('non-finite objective or gradient')
    return grad,info
if __name__=='__main__':
    prepare_plan()
    cache('pilot')

