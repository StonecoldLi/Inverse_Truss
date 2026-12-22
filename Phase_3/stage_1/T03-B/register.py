"""Preflight on already audited delta records. No access to raw observation packages."""
from collections import defaultdict,Counter
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import splu
run('observations.py')
split=read(A/'split.csv');cases=read(A/'private/cases.csv');selected=read(A/'private/selected.csv')
exclude={(r['tag'],r['member']) for r in read(A/'exclude.csv')}
assert len(exclude)==75 and len(cases)==6211 and len(selected)==930
assert [r['g'] for r in split]==ids and all(len(set(q[k] for q in split))==55 for k in ['parent','geometry_id','project_id'])
layout=read(A/'layout.csv')
assert len(read(A/'controls/packet.csv'))==55
assert obj(A/'controls/audit.json')['overlap']==0 and obj(A/'checks/validation.json')['delta_files']==185
groups=defaultdict(list);base=defaultdict(set);noise=defaultdict(set);rods=defaultdict(set)
for r in cases:
    assert r['loads']=='C06|W+X' and r['unit']=='mm'
    g=r['g'];groups[g].append(r)
    if r['noise']!='clean':
        k=(g,r['pool'],r['fold'],r['group'])
        base[r['baseline_id']].add(k);noise[r['innovation_id']].add(k)
        for key in ['member','member2']:
            if r[key]:
                assert (r['tag'],r[key]) not in exclude
                rods[g,r[key]].add(r['pool'])
assert len(base)==2604 and len(noise)==2010 and all(len(v)==1 for db in (base,noise,rods) for v in db.values())
requests=[];selectors=[];tests=[];nfit=0
for s in split:
    g=s['g'];f=int(s['fold']);train=s['role']=='train'
    assert train==(int(g)<25) and f==(int(g) if train else int(g)-25)%3
    with np.load(A/'registry'/(g+'.npz'),allow_pickle=False) as z:
        x={k:z[k] for k in 'xyz_m node_ids connectivity length_m E_Pa area_m2 fixed free pick force sigma member_ids'.split()}
    p=x['pick'];L=[r for r in layout if r['g']==g]
    assert [(r['node'],int(r['slot']),int(r['dof']),r['axis'],r['unit'],int(r['rank'])) for r in L]==[
        (x['node_ids'][j],j,3*j+2,'Z','mm',k+1) for k,j in enumerate(p)]
    ij=x['connectivity'];m=len(ij);xyz=x['xyz_m'];free=x['free']
    assert np.array_equal(free,np.setdiff1d(np.arange(xyz.size),x['fixed']))
    v=(xyz[ij[:,1]]-xyz[ij[:,0]])/x['length_m'][:,None]
    b=csr_matrix((np.c_[-v,v].ravel(),(3*ij[:,:,None]+np.arange(3)).ravel(),np.arange(0,m*6+1,6)),shape=(m,xyz.size))[:,free]
    K=b.T@diags(x['area_m2']*x['E_Pa']/x['length_m'])@b
    u=splu(K.tocsc()).solve(x['force'].reshape(2,-1).T[free])*1000
    z=u[free%3==2]
    sig=np.maximum(.01,.005*np.sqrt((z**2).mean(0)))
    assert np.array_equal(sig,x['sigma']) and len(p)==(len(z)+9)//10
    assert set(3*p+2)<=set(free)
    obs=inference(g,x);batch=groups[g]
    assert len(batch)==len(obs['valid'])
    nreject=0
    for broken in [dict(obs,current=obs['delta_mm']),dict(obs,baseline=None),dict(obs,member=None),dict(obs,valid=~obs['valid']),dict(obs,sigma_mm=-obs['sigma_mm'])]:
        try:check(broken,len(p),sig)
        except ValueError:nreject+=1
    assert nreject==5
    for j,q in enumerate(batch):
        assert int(q['row'])==j and q['tag']==s['tag'] and q['fold']==s['fold'] and q['parent']==s['parent']
        assert np.all(obs['sigma_mm'][j]==(sig if q['noise']!='fixed' else .01))
        if q['member']:assert str(x['member_ids'][int(q['i'])])==q['member']
        if q['pool']=='fit' and q['kind']!='clean':continue
        requests.append(dict(g=g,row=j,eval_fold=f))
        if q['kind']=='healthy':requests.append(dict(g=g,row=j,eval_fold=(f-1)%3))
        if not train and q['noise']=='main' and (q['kind']=='healthy' or q['kind']=='single' and float(q['d']) in (.1,.25)):
            selectors.append(dict(g=g,row=j,eval_fold=(f+1)%3,i=q['i'],d=q['d']))
    if train:
        y,truth=fitting(g,x)
        fit=[r for r in batch if r['pool']=='fit' and r['kind'] in ('healthy','single')]
        ctr=[q for q in batch if q['kind']=='clean'];assert len(ctr)==1 and len(fit)==80
        for k in FIELDS:assert np.array_equal(y[k],obs[k][[int(q['row']) for q in fit+ctr]])
        assert [int(r['i']) for r in fit]==truth['i'].tolist() and [float(r['d']) for r in fit]==truth['d'].tolist()
        nfit+=len(fit)
    tests.append(dict(g=g,reads=len(batch),physical_points=len(p),full_z=len(z),sigma_C06=sig[0],sigma_WX=sig[1],rejected=nreject))
assert nfit==2000 and len(selectors)==720 and len(requests)==450+100+100+450+25+2436+820,len(requests)
table('requests.csv',requests);table('split.csv',split)
table('selection/labels.csv',selectors)
dump('checks.json',dict(nfit=nfit,bindings=185,requests=len(requests),excluded=len(exclude),baselines=len(base),innovations=len(noise),overlap=0,tests=tests,
    mask_evidence='T03-A_Review/1.1 and SHA-bound replay masks; no private raw package access',prior={k.as_posix():sha(k) for k in refs}))
dump('config.json',dict(version='T03-B.1',seeds=seeds,arms=arms,noise_seed=11,max_steps=10000,every=250,patience=8,batch=4,
    optimizer='AdamW',lr=.001,weight_decay=.01,gradient_clip=5.,width=24,attention=8,layers=3,theta=.05,mechanism='M',loads=['C06','W+X'],
    primary=[.1,.25],strong=[.5,.8],sigma_floor_mm=.01,baseline='independent paired delta',delta_inputs=sha(A/'delta_pins.json'),
    fixed={k:sha(k) for k in ['plan.md','register.py','split.csv','requests.csv','checks.json','observations.py']},selection=sha('selection/labels.csv')))
log.update(nfit=nfit,requests=len(requests),config=sha('config.json'))
