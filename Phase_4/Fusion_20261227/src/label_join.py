"""Reconcile nominal member numbers by *unordered* experimental endpoints.
Does not edit the historical model, source arrays or any measurement files.
The regenerated label file has physical IDs 10,16,28, in that order.
"""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,hashlib,sys,math,itertools,datetime,argparse
import numpy as np
SRC=Path(__file__).resolve().parent
BASE=SRC.parent
ROOT=BASE.parents[1]
D=BASE/'lab_transfer'
R=BASE/'results'
LAB=ROOT/'Phase_4/Dataset/试验方案设计/1_杆件级损伤反演'
PRE=LAB/'2_DL+FT分析/2_ML+FEM'
O=PRE/'outputs'
MOD=LAB/'1_已知杆件损伤程度识别_DS'
T=MOD/'data'
ALIGN=O/'10_health_alignment'
OLD=O/'11_exp_inference'
BARS=(10,16,28)
TOP=(18,14,10,6,2)
PHI=tuple('z'+str(k)for k in TOP)
def read(p):
    with p.open('r',encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def serial(x):
    if isinstance(x,(np.generic,np.ndarray)):return x.tolist()
    raise TypeError(str(type(x)))
def report(p,a):
    p.write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False,default=serial),encoding='utf8')
def show(z):return '|'.join(str(int(x))for x in z)
def parse(s):return tuple(int(x)for x in s.split('|'))
def digest(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def cat(z):
    a=np.asarray(z,dtype=int)
    return np.where(a<0,-a,np.where(a>3,2,(a>0).astype(int)))
def normal(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)
def fmatrix(freq,phi):
    p=normal(phi);mac=(p@p[0])**2
    return np.column_stack((freq,(freq-freq[0])/freq[0],phi,phi-phi[0],mac))
def check_source(dest):
    sources=[PRE/s for s in ('workflow.md','step3_feature_builder.py','step10_health_align.py','step11_exp_inference.py',
        'data/case_state_manifest_long.csv','data/all_cases_modal_results_processed.csv','data/exp_data/modal_identification_result.csv')]
    sources+=[O/s for s in ('05_splits.npz','06_routeB_subset_report.csv','labels/y_routeA_state.npy','labels/y_routeB_state.npy','features/X_routeA_M1only.npy',
        '10_health_alignment/X_exp_M1only.npy','10_health_alignment/X_exp_M1only_corrected.npy','10_health_alignment/domain_corrections.json',
        '11_exp_inference/exp_inference_by_condition.csv','11_exp_inference/exp_inference_by_record.csv')]
    sources+=[MOD/'APDL_code/pratt_truss_damage_batch.txt',PRE.parent/'APDL建模/任意杆件随机组合1000工况_APDL命令流.txt']
    assert digest(PRE/'data/exp_data/modal_identification_result.csv')==digest(T/'modal_identification_result.csv')
    rows=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=digest(p))for p in sources]
    write(dest/'sources.csv',rows)
    return len(rows)
def endpoints():
    # Diagram reproduced in the lab deck, no dependency on commercial solver modules.
    top=[1]+list(range(2,21,2));bottom=list(range(3,20,2))
    ans={2:(1,2)}
    for j in range(1,10):ans[4*j]=(top[j],top[j+1])
    for j in range(8):ans[6+4*j]=(bottom[j],bottom[j+1])
    for j in range(9):ans[3+4*j]=(bottom[j],top[j+1])
    for j in range(5):ans[1+4*j]=(top[j],bottom[j])
    for j in range(5,10):ans[1+4*j]=(top[j+1],bottom[j-1])
    assert sorted(ans)==list(range(1,38))
    return {i:tuple(sorted(t))for i,t in ans.items()}
def mapping(dest):
    A=np.load(O/'labels/y_routeA_state.npy',allow_pickle=False)
    B=np.load(O/'labels/y_routeB_state.npy',allow_pickle=False)
    X=np.load(O/'features/X_routeA_M1only.npy',allow_pickle=False)
    assert np.array_equal(B,A[:,np.array(BARS)-1])and X.shape==(2000,13)
    raw=np.full((2000,37),-1,dtype=int);end={};desc={}
    with (PRE/'data/case_state_manifest_long.csv').open(encoding='utf-8-sig',newline='')as f:
        for line,q in enumerate(csv.DictReader(f),1):
            c,b,t=map(int,[q['case_id'],q['bar_id'],q['state']])
            key=tuple(sorted([int(q['exp_node_a']),int(q['exp_node_b'])]))
            assert 1<=b<=37 and 1<=c<=2000 and 0<=t<=6 and raw[c-1,b-1]==-1
            assert end.setdefault(b,key)==key and desc.setdefault(b,q['group_desc'])==q['group_desc']
            raw[c-1,b-1]=t
    assert line==74000 and np.array_equal(raw,A)
    exp=endpoints();rev={e:i for i,e in end.items()};inv={e:i for i,e in exp.items()}
    assert set(inv)==set(rev)and len(rev)==37
    perm=[rev[exp[i]]for i in range(1,38)]
    assert [perm[k-1]for k in BARS]==[12,5,8]
    write(dest/'member_map.csv',[dict(experiment_id=i,exp_i=exp[i][0],exp_j=exp[i][1],bank_id=rev[exp[i]],member_group=desc[rev[exp[i]]],
             replaceable=int(i in BARS),experiment_if_same_number=inv[end[i]],same_id=int(i==rev[exp[i]]))for i in range(1,38)])
    # Cross-check the two modes from the stored processed modal table.
    hz=np.full((2000,2,5),np.nan);phi=hz.copy()
    with (PRE/'data/all_cases_modal_results_processed.csv').open(encoding='utf-8-sig',newline='')as f:
        for n,q in enumerate(csv.DictReader(f),1):
            i=int(q['case_id'])-1;j=int(q['mode'])-1;k=TOP.index(int(q['exp_node']))
            assert 0<=i<2000 and j in (0,1) and np.isnan(hz[i,j,k])
            hz[i,j,k]=float(q['freq_Hz']);phi[i,j,k]=float(q['UZ_norm'])
    assert n==20000 and np.isfinite(hz).all()and np.isfinite(phi).all()and np.ptp(hz,axis=2).max()==0
    assert np.allclose(fmatrix(hz[:,0,0],phi[:,0]),X,atol=2e-9,rtol=0.)
    # Evaluate the printed modular state rule up to row 2,000. The text itself sets NCASE=1000.
    rule=np.zeros_like(A)
    for i in range(2,2001):
        for k in range(1,(i*13+20260611)%6+2):
            b=(i*110351+k*12345+20260611)%37+1
            assert not rule[i-1,b-1]
            rule[i-1,b-1]=(i*71+b*19+k*31+20260611)%6+1
    assert np.array_equal(rule,A)
    full=A[:,np.array(perm)-1];F=full[:,np.array(BARS)-1]
    sel=np.arange(2000);copies=defaultdict(list)
    for j,a in enumerate(full):copies[tuple(a.tolist())].append(j)
    ids=[x[0]for x in copies.values()]
    dup=[x for x in copies.values()if len(x)>1]
    assert len(ids)==223 and all(np.all(X[x]==X[x[0]])for x in dup)
    assert np.all(full[223:]==full[1:-222]) and np.all(X[223:]==X[1:-222])
    assert len(np.unique(X,axis=0))==223
    assert all(np.array_equal(hz[x],np.repeat(hz[x[:1]],len(x),axis=0)) for x in dup)
    assert all(np.array_equal(phi[x],np.repeat(phi[x[:1]],len(x),axis=0)) for x in dup)
    split=[];assign={};fold={}
    with np.load(O/'05_splits.npz',allow_pickle=False)as s:
        for split_name,k in [('random',''),('combination','combo_')]:
            tr=s[k+'train_idx']
            train={tuple(row)for row in full[tr]}
            test_labels=['test'] if k else ['val','test']
            checkidx=list(tr)
            roles={int(i):'train'for i in tr}
            for part in test_labels:
                te=s[k+part+'_idx'];ee=[tuple(row)for row in full[te]]
                checkidx.extend(te);roles.update({int(i):part for i in te})
                match=np.array([z in train for z in ee])
                split.append(dict(fold=split_name,partition=part,n_train=len(tr),unique_train=len(train),
                     rows=len(te),states=len(set(ee)),rows_seen=int(match.sum()),unique_seen=len(train&set(ee)),
                     changed=len(te)-(F[te]==0).all(1).sum(),candidate_pairs=int((np.count_nonzero(F[te],1)>=2).sum())))
            assert np.array_equal(sorted(checkidx),sel)
            fold[split_name]=roles
    write(dest/'split_checks.csv',split)
    rows=[]
    for i,(a,b,phys)in enumerate(zip(full,B,F)):
        n=np.count_nonzero(a);z=copies[tuple(a)]
        rows.append(dict(case=i+1,representative=z[0]+1,multiplicity=len(z),n_total=n,random=fold['random'][i],combination=fold['combination'][i],
             old_10=b[0],old_16=b[1],old_28=b[2],state_10=phys[0],state_16=phys[1],state_28=phys[2],
             n_outside=n-np.count_nonzero(phys),f1_Hz=X[i,0]))
    write(dest/'cases_2000.csv',rows)
    # Never reuse a fold built on the repeated rows as a new validation protocol.
    np.savez_compressed(dest/'aligned_2000.npz',case_id=sel+1,experimental_id_to_bank_id=np.array(perm),
        y_exp37=full,y_exp3=F,exp3_ids=np.array(BARS),has_outside=np.count_nonzero(full,axis=1)>np.count_nonzero(F,axis=1),
        X_M1=X,representative_row_0based=np.array(ids),phi_nodes=np.array(TOP))
    return full,F,B,X,ids,copies,dict(n_sources=check_source(dest),same_number=sum(i==j for i,j in enumerate(perm,1)),
            old_means=[inv[end[k]]for k in BARS],n_cases=len(A),distinct_full_states=len(copies),distinct_X=len(np.unique(X,axis=0)),
            repeated_222_matches=int(np.all(full[223:]==full[1:-222],axis=1).sum()),multiplicity={str(k):v for k,v in Counter(len(x)for x in copies.values()).items()},
            n_joint=int((np.count_nonzero(F,1)>=2).sum()),n_target_only_nonhealthy=int(sum(q['n_outside']==0 and q['n_total']>0 for q in rows)),
            n_rows_changed=int((F!=B).any(1).sum()),split=split)
def union(dest):
    full,F,B,X,ids,copies,meta=mapping(dest)
    state=np.zeros((343,37),int);freq=np.zeros(343);phi=np.zeros((343,5))
    prior=read(T/'case_manifest.csv');assert len(prior)==343
    for i,rec in enumerate(prior):
        key=tuple(int(rec[f'state_m{a}'])for a in BARS)
        assert int(rec['case_id'])==i+1 and i==49*key[0]+7*key[1]+key[2]
        rows=read(T/f'damage_modal_results_remapped/case_{i+1}_remapped.csv')
        assert len(rows)==10 and all(int(x['case_id'])==i+1 and tuple(int(x[f'state_m{a}'])for a in BARS)==key for x in rows)
        assert [int(q['exp_node'])for q in rows]==list(TOP)*2 and [int(q['mode'])for q in rows]==[1]*5+[2]*5
        state[i,np.array(BARS)-1]=key
        freq[i]=float(rows[0]['freq_Hz']);phi[i]=[float(q['UZ_norm'])for q in rows[:5]]
    feats=fmatrix(freq,phi)
    assert len(np.unique(feats,axis=0))==343 and np.max(abs(np.linalg.norm(phi,axis=1)-1))<5e-8
    allstates={tuple(a):i for i,a in enumerate(state)}
    matches=[];train=[]
    for name,y in [('endpoint',F),('same_number',B)]:
        for i in ids:
            if np.count_nonzero(full[i])!=np.count_nonzero(y[i]):continue
            j=int(y[i]@[49,7,1]);diff=abs(X[i,0]-freq[j]);shape=np.linalg.norm(X[i,2:7]-phi[j])
            matches.append(dict(key=name,bank_case=i+1,template_case=j+1,triple=show(y[i]),freq_bank=X[i,0],freq_template=freq[j],
                difference_Hz=diff,shape_l2=shape))
            if name=='endpoint':assert np.array_equal(full[i],state[j]) and diff<1e-10 and shape<1e-8
    assert len(matches)==8
    write(dest/'library_overlap.csv',matches)
    # New rows use the more precise stored 2000-bank features for duplicate physical states.
    def append(z,x,bank,template):
        train.append(dict(uid=len(train)+1,bank_case=bank,template_case=template,source='both'if bank and template else 'bank'if bank else 'template',
            n_active=int(np.count_nonzero(z)),n_outside=int(np.count_nonzero(z)-np.count_nonzero(z[np.array(BARS)-1])),
            f1_Hz=x[0],**dict(zip(PHI,x[2:7])),**{'m%02d'%(k+1):u for k,u in enumerate(z)}))
    for i in ids:append(full[i],X[i],i+1,(allstates[tuple(full[i])]+1 if tuple(full[i]) in allstates else ''))
    for j,a in enumerate(state):
        if tuple(a)not in copies:append(a,feats[j],'',j+1)
    assert len(train)==562
    write(dest/'training_unique.csv',train)
    np.savez_compressed(dest/'aligned_343.npz',case_id=np.arange(1,344),y_exp37=state,y_exp3=state[:,np.array(BARS)-1],exp3_ids=np.array(BARS),
              X_M1=feats,phi_nodes=np.array(TOP))
    meta.update(unique_union=len(train),template_count=343,shared_states=sum(q['source']=='both'for q in train))
    report(dest/'alignment.json',meta)
    return meta
def create(name):
    out=BASE/'work'/(name+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    return out
def compare(dest,baseline=D):
    out={}
    for p in sorted(dest.iterdir()):
        q=baseline/p.name
        if p.suffix=='.npz' and q.exists():
            with np.load(p,allow_pickle=False)as a,np.load(q,allow_pickle=False)as b:
                ok=set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k])for k in a.files)
                out[p.name]='same arrays' if ok else 'check'
        else:out[p.name]='identical'if q.is_file() and digest(q)==digest(p)else 'check'
    print(dest,out)
    if 'check'in out.values():raise ValueError('Result files differ. Confirm numerical environment before comparing.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks require Python assertions')
    dest=create('labjoin')
    print(union(dest));compare(dest)

