"""Independent offline checks of the real-lab supplement. Uses NumPy only."""
from collections import Counter
from itertools import permutations,product
from pathlib import Path
import csv,json,numpy as np
B=Path(__file__).resolve().parents[1]
D=B/'lab_transfer'
RODS=[10,16,28]
def get(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def rows(s):return get(D/(s+'.csv'))
def vec(s):return tuple(map(int,s.split('|')))
def read(s):
    with np.load(D/('aligned_'+s+'.npz'),allow_pickle=False)as z:return {k:z[k]for k in z.files}
def independent_map():
    # Collapse the mid-nodes of the first archived MAPDL model.
    text=(B/'results/labqa.inp').read_text(encoding='ascii').split('\nTYPE,2\n')[0]
    en={int(s.split(',')[1]):set(map(int,s.split(',')[2:]))for s in text.splitlines()if s.startswith('EN,')}
    for j in RODS:
        assert 100+j in en[j]&en[100+j]
        en[j]=en[j]^en.pop(100+j)
    p=rows('member_map');assert len(p)==len(en)==37
    perm=[int(q['bank_id'])for q in p]
    assert sorted(perm)==list(range(1,38))
    for i,q in enumerate(p,1):
        assert en[i]=={int(q['exp_i']),int(q['exp_j'])}and int(q['experiment_id'])==i
        assert perm.index(i)+1==int(q['experiment_if_same_number'])!=i
    assert [perm[i-1]for i in RODS]==[12,5,8]
    return perm
def audit_banks():
    perm=independent_map()
    union=rows('training_unique');cases=rows('cases_2000')
    assert len(cases)==2000 and len(union)==562
    old=read('2000');tri=read('343')
    Y=old['y_exp37'];X=old['X_M1']
    assert list(old['experimental_id_to_bank_id'])==perm
    # Reconstruct the entire historical label array from the printed arithmetic.
    i=np.arange(2,2001);long=np.zeros((2000,37),int)
    for k in range(1,7):
        t=i[(i*13+20260611)%6>=k-1]
        b=(t*110351+12345*k+20260611)%37
        long[t-1,b]=1+(t*71+(b+1)*19+k*31+20260611)%6
    assert np.array_equal(Y,long[:,np.array(perm)-1])
    col=np.array(RODS)-1;assert np.array_equal(old['y_exp3'],Y[:,col])
    a=long[:,col]
    assert np.array_equal(a,np.array([[int(q['old_'+str(x)])for x in RODS]for q in cases]))
    assert np.array_equal(Y[:,col],np.array([[int(q['state_'+str(x)])for x in RODS]for q in cases]))
    assert np.array_equal(old['has_outside'],[int(q['n_outside'])>0 for q in cases])
    assert np.count_nonzero(np.any(Y[:,col]!=a,axis=1))==937
    assert len(set(map(tuple,Y)))==len(set(map(tuple,X)))==223
    assert np.allclose(X[:,1],X[:,0]/X[0,0]-1,rtol=0,atol=2e-16)
    prior=tri['y_exp37'];assert np.array_equal(prior[:,col],list(product(range(7),repeat=3)))
    assert np.count_nonzero(np.delete(prior,col,axis=1))==0
    assert len(set(map(tuple,Y))&set(map(tuple,prior)))==4
    z=np.array([[int(q['m%02d'%i])for i in range(1,38)]for q in union])
    assert set(map(tuple,z))==set(map(tuple,Y))|set(map(tuple,prior))
    assert np.array_equal(Y[old['representative_row_0based']],z[:223])
    for j,q in enumerate(union):
        f=float(q['f1_Hz']);shape=np.array([float(q['z'+str(u)])for u in [18,14,10,6,2]])
        for k,model in [('bank_case',old),('template_case',tri)]:
            if q[k]:
                t=int(q[k])-1
                assert np.array_equal(z[j],model['y_exp37'][t])
                assert f==model['X_M1'][t,0] and np.linalg.norm(shape-model['X_M1'][t,2:7])<1e-8
    assert not np.any(np.count_nonzero(Y[:,col],1)>1)
    for record in rows('split_checks'):
        val=[tuple(x)for x in X];k=record['fold']
        tr={x for x,q in zip(val,cases)if q[k]=='train'};te=[x for x,q in zip(val,cases)if q[k]==record['partition']]
        assert sum(z in tr for z in te)==int(record['rows_seen'])
        assert len(te)==int(record['rows']) and len(set(te))==int(record['states'])and len(tr)==int(record['unique_train'])
    return old,tri
def audit_folds():
    key=lambda r:(int(r['group']),int(r['condition']))
    meta=rows('legacy_extract');hit=get(B/'results/modal_hits.csv')
    labels={key(q):vec(q['state'])for q in get(B/'results/modal_conditions.csv')}
    assert len(hit)==len(meta)==69
    for h,m in zip(hit,meta):
        assert key(h)==key(m) and h['source_label']==m['name']and h['rep']==m['rep']
        assert labels[key(m)]==vec(m['state'])
    sets={key(q)for q in meta if int(q['condition'])>1}
    ids={k+1 for k,q in enumerate(meta)if key(q) in sets};assert len(sets)==24 and len(ids)==59
    folds=rows('folds')
    assert len(folds)==177
    for row in folds:
        j=int(row['hit']);a,b=key(row);assert j in ids and key(meta[j-1])==(a,b)
        removed={'hit':{j},'condition':{h for h in ids if key(meta[h-1])==(a,b)},'group':{h for h in ids if key(meta[h-1])[0]==a}}
        train=set(vec(row['indices']));assert train==ids-removed[row['split']]and int(row['nearest'])in train
    obs=rows('observed_scores')
    assert len(obs)==24
    blocks=[]
    for g in range(1,5):
        part=[q for q in obs if int(q['group'])==g]
        outs=[]
        for v in set(permutations(int(q['legacy_vote'])for q in part)):
            outs.append(sum(k in vec(t['truth'])for k,t in zip(v,part)))
        blocks.append(outs)
    count=Counter(sum(s)for s in product(*blocks))
    det=json.loads((D/'observed.json').read_text('utf8'))
    assert dict(count)=={int(k):z for k,z in det['permutation'].items()}
    assert sum(count.values())==1050 and count[16]==12
    for q in obs:
        truth={b for b,t in zip(RODS,labels[key(q)])if t}
        assert truth==set(vec(q['truth']))
        assert int(q['legacy_vote'])in vec(q['votes']) and int(q['hit_legacy_vote'])==int(int(q['legacy_vote'])in truth)
    assert sum(int(q['hit_legacy_vote'])for q in obs)==sum(int(q['hit_always_10'])for q in obs)==16
    results=rows('group_decisions');hits=rows('hit_scores')
    assert len(results)==432 and len(hits)==1062
    store={}
    for q in hits:
        j=int(q['hit'])
        assert j in ids and key(q)==key(meta[j-1])
        store.setdefault((q['split'],q['model'],key(q)),[]).append([float(q[b+str(v)])for b in ('active','B','S')for v in RODS])
    for q in results:
        scores=np.array(store[q['split'],q['method'],key(q)]).mean(0).reshape(3,3)
        guess=tuple(0 if u<=.5+1e-12 else 2 if w>v+1e-12 else 1 for u,v,w in scores.T)
        y=tuple(abs(h)if h<0 else (1 if 0<h<=3 else 2 if h>3 else 0)for h in labels[key(q)])
        assert guess==vec(q['prediction'])and y==vec(q['kind'])
        assert int(q['n_wrong'])==sum(bool(x)!=bool(z)for x,z in zip(guess,y))
        assert int(q['exact'])==(int(q['n_wrong'])==0) and int(q['typed'])==(guess==y)
    for q in rows('group_scores'):
        a=[r for r in results if (q['method'],q['split'])==(r['method'],r['split'])and
              q['subset']in ('all','z'+r['group'],'single'if int(r['n_true'])==1 else 'multiple')]
        for k in ('any_hit','exact','typed','n_wrong','false_positive','false_negative','inactive'):
            assert sum(int(r[k])for r in a)==int(q[k])
    return meta
def n5(train,samples):
    blocks=[]
    for start in range(0,len(samples),60):
        block=samples[start:start+60]
        d=np.linalg.norm(block[:,None]-train,axis=-1)
        blocks.append(np.partition(d,4,axis=1)[:,:5].mean(1))
    return np.concatenate(blocks)
def audit_forests(a,t,meta,folder):
    with np.load(folder/'forest_scores.npz',allow_pickle=False)as p:
        cube=p['probabilities'];u=p['features'];banks=p['libraries'].tolist();maps=p['mappings'].tolist()
    assert cube.shape==(5,5,316,3,7) and np.min(cube)>=-1e-10 and abs(cube.sum(-1)-1).max()<1e-12
    truth=np.array([vec(q['kind'])for q in meta])!=0
    healthy=np.flatnonzero(~np.any(truth,1))
    groups=np.array([int(q['group'])for q in meta]);case=np.array([int(q['condition'])for q in meta])
    check=get(folder/'forest.csv');cases=get(folder/'forest_conditions.csv')
    archived=np.array([[float(q['prob'+str(k)])for k in RODS]for q in meta])
    assert len(check)==20 and len(cases)==480
    prob=cube[:,:,:,: ,1:].sum(-1).mean(1)
    assert (prob[0,:69].argmax(1)==archived.argmax(1)).sum()==(69 if folder==D else 68)
    if folder==D:assert np.array_equal(prob[0,:69],archived)
    states=np.argmax(cube,axis=-1)
    mode=np.stack([(states==v).sum(axis=1)for v in range(7)],axis=-1).argmax(-1)
    for b,bank in enumerate(banks):
        for j,name in enumerate(maps):
            p=prob[b,69*j:69*(j+1)];loo=prob[b,276+j*10:286+j*10]
            orig=(mode[b,j*69:(j+1)*69][healthy]>0).any(1)
            rep=(mode[b,276+j*10:286+j*10]>0).any(1)
            rec=[q for q in check if q['library']==bank and q['features']==name][0]
            assert int(rec['healthy_05_any'])==(p[healthy].max(1)>.5).sum()
            assert int(rec['healthy_loo_05_any'])==(loo.max(1)>.5).sum()
            assert int(rec['healthy_argmax_any'])==orig.sum() and int(rec['healthy_loo_argmax_any'])==rep.sum()
            part=[q for q in cases if q['library']==bank and q['features']==name];assert len(part)==24
            for r in part:
                I=(groups==int(r['group']))&(case==int(r['condition']))
                actual=truth[I][0]
                predicted=p[I].mean(0)>.5
                pick=np.bincount(np.argmax(p[I],axis=1),minlength=3).argmax()
                assert int(r['top_vote'])==RODS[pick] and int(r['hit_vote'])==actual[pick]
                assert vec(r['actual'])==tuple(actual)and vec(r['guess'])==tuple(predicted)
                assert int(r['exact'])==np.array_equal(actual,predicted)
            for k,k2 in [('vote','hit_vote'),('mean','hit_mean'),('exact','exact'),('n_wrong','n_wrong'),('total_positive','n_called')]:
                assert sum(int(q[k2])for q in part)==int(rec[k])
    x=a['X_M1']
    for model,subset in [(x,banks[:2]),(x[a['representative_row_0based']],['unique']),(t['X_M1'],banks[3:])]:
        # Repeated rows make 1999 train-to-train KNN distances exactly zero.
        if len(model)==2000:
            _,c=np.unique(model,axis=0,return_counts=True)
            assert c[c>=5].sum()==1999
            eps=0.
        else:eps=float(np.percentile(n5(model,model),95))
        scores=n5(model,u[:276]).reshape(4,69)
        for q in check:
            if q['library']not in subset:continue
            assert abs(eps-float(q['ood_threshold']))<1e-10
            assert int(q['outside'])==sum(scores[maps.index(q['features'])]>eps)
    return len(check)
def recount():
    old,tri=audit_banks();meta=audit_folds()
    n=sum(audit_forests(old,tri,meta,f)for f in (D,D/'sklearn_1.0.2'))
    return dict(physical_members=37,old_cases=2000,distinct=223,joined=562,archive_rows_recovered=69,forest_branches=n,folds=177,permutations=1050)
if __name__=='__main__':
    if not __debug__:raise ValueError('No -O')
    print(recount())

