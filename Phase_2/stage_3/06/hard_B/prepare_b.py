"""Verify the locked A evidence and match S data to the original B11 slot order."""
from hard06 import *
from concurrent.futures import ProcessPoolExecutor

def prerequisites():
    assert sha(ROOT/'manifest_A.csv')=='72e144f95c925dd66e75acb9a2b7d4880a8d99ca42de49ae8ac19c31f6a788c6'
    for r in read('manifest_A.csv'):
        p=ROOT/r['path']
        if p.name=='RESULTS.md':
            assert b.hashlib.sha256(p.read_bytes()[:int(r['bytes'])]).hexdigest()==r['sha256']
        else:assert sha(p)==r['sha256']
    for name,h in js('plan.json')['input_sha'].items():assert sha(ROOT/name)==h
    a=js('audit_A.json')
    assert a['implementation_verified'] and a['eligible_B'] and a['failed']==0
    assert a['common']==a['planned']==2790 and a['loads']==930 and a['min_actual_minus_bound']>=0
    raw=read('recovery_checks.csv')
    cols=[q+'_reconstruct' for q in Q]+['FE_N','FE_R','FE_free','free_change','u_change','dev_score_diff']
    assert all(bool(r['dev_score_diff'])==(r['group']!='train_template') for r in raw)
    assert sum(bool(r['dev_score_diff']) for r in raw)==1980
    peak={k:max(abs(float(r[k])) for r in raw if k!='dev_score_diff' or r['group']!='train_template') for k in cols}
    assert max(peak.values())<1.e-10 and len({(r['tag'],r['key'],r['seed']) for r in raw})==2790
    assert all(r['common']=='1' for r in raw)
    _,proof=heads()
    split=read(D/'scale_split.csv')
    assert [r['S_tag'] for r in split]==b.tr and len(split)==len(set(r['S_parent'] for r in split))==130
    assert len(b.sel)==18 and set(b.sel)=={r['tag'] for r in read('roster.csv') if r['group']=='dev_template'}
    assert js(D/'D.json')['preferred_06']=='S'
    slots=read(A/'healthy_slots.csv')
    assert len(slots)==6500 and len(b.keys)==50
    for j,r in enumerate(split):
        t=r['S_tag']
        assert int(r['position'])==j and slots[j*50:(j+1)*50]==read(A/'slots'/f'{t}.csv')
        assert all(v['parent']==r['S_parent'] for v in slots[j*50:(j+1)*50])
    init=[]
    for seed in seeds:
        W=start(seed)
        I=order(seed)
        assert I.size==320000 and len(np.unique(I))==6500
        init.append(dict(seed=seed,**{f'w{j}':b.digest(w) for j,w in zip(WIDS,W)},
                         nparams=sum(w.size for w in W),Hplus_index=b.digest(I),positions=I.size))
    table(B/'initial.csv',init)
    dump(B/'plan_b.json',dict(scope='06.1B',distribution='S',model='B11 H+ u-only',state='H',
         A_manifest=sha(ROOT/'manifest_A.csv'),A_checks=peak,baseline=proof,initial=init,
         loss='mean squared relative u,N,R',lambda_=0,optimizer='Adam',lr=.001,
         betas=[.9,.999],eps=1e-8,batch=16,steps=20000,selection_every=100,
         primary='fixed 20k, S1-S3 18 x 4, compare hard to direct',extra='same-weight recovered, S4/S5 separate',
         selection='18 x (30 templates mean + 4 inner mean) / 2, no early stop',seeds=seeds,
         loader='02 train/select/dev',ntrain=130,slots=6500,select=612,
         source=sha(B/'hard06.py'),python=sys.version,numpy=np.__version__,platform=b.platform.platform()))
    print('A / S / H+ / initial / orders verified',peak,flush=True)

def prepare(t):
    x,F,Y=fetch(t)
    k=x['E_Pa']*x['area_m2']/x['length_m']
    keys=b.keys if t in b.tr else templates+inner
    ref=read(A/'slots'/f'{t}.csv')
    assert len(ref)==len(keys)==len(F)
    view='train' if t in b.tr else 'select'
    for i,r in enumerate(ref):
        assert (t,str(i),keys[i],'H',view)==tuple(r[z] for z in ('tag','slot','key','state','view'))
        assert b.digest(F[i])==r['force_sha'] and b.digest(k)==r['stiffness_sha']
    Z,truth=stats(x,F,Y)
    if view=='train':Z=averaged(Z)
    assert all(np.isfinite(v).all() and v.dtype==np.float64 for v in Z.values())
    path=cache_path(t)
    b.pack(path,**Z)
    return dict(view=view,tag=t,parent=ref[0]['parent'],count=len(F),k_sha=b.digest(k),
                F_sha=b.digest(F),**{q+'_sha':b.digest(Y[q]) for q in Q},**truth,
                slots_sha=sha(A/'slots'/f'{t}.csv'),stats_sha=sha(path))

if __name__=='__main__':
    prerequisites()
    receipt=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k,r in enumerate(pool.map(prepare,b.tr+b.sel),1):
            receipt.append(r)
            if k%30==0:print('cached',k,flush=True)
    assert sum(r['count'] for r in receipt)==7112
    table(B/'cache_checks.csv',receipt)
    print('complete',len(receipt),{k:max(r[k] for r in receipt) for k in ['FE_N','FE_R','FE_free']})

