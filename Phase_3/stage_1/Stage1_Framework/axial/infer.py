"""Precommitted stations only. Estimator shared with the primary exploratory comparison."""
def axview(x,gaugeset):
    k={int(i):j for j,i in enumerate(x['U'])}
    ids=x['ids'];h=x['rho']
    p=int(x['p'])
    sites=[];t=[];readings=[];scales=[];z=0
    for item in gaugeset:
        i=int(item['slot'])
        if item['kind']=='Z':
            sites.append('Z/'+x['nodes'][i])
            assert x['nodes'][i]==item['id']
            t.append(x['T'][:,i,:])
            readings.append(x['delta'][:,i,:])
            scales.append(x['sigma']);z+=1
        else:
            assert item['kind']=='axial' and ids[i]==item['id']
            sites.append('axial/'+ids[i]+'/'+item['end1']+'/'+item['end2'])
            t.append(x['Q'][k[i],:,None]*x['N'])
            readings.append(x['delta_ue'][:,k[i],:])
            scales.append([5.,5.])
    assert len(sites)==len(set(sites)) and len(sites) in (p,2*p)
    s=np.array(scales)
    D=np.ascontiguousarray((np.stack(t,axis=1)/(math.sqrt(2.)*s)).reshape(len(h),-1))
    a=np.einsum('ij,ij->i',D,D)
    ds=np.array([.1,.25,.5,.8])[:,None]
    c=ds/(1-ds*h)
    tem=dict(ids=ids,h=h,scale=s,U=D,a=a,c=c,amps=ds,cap=.8/(1-.8*h),cost=.5*c**2*a,
         logclass=np.log(class_prior(x['role'])),uniform=-math.log(len(h)),nloc=len(sites),projection=None,physical_ids=tuple(sites))
    return tem,np.stack(readings,axis=1),z,len(sites)-z

def do_axinfer():
    cod=json.loads((X/'templates.json').read_bytes())
    obs=json.loads((X/'observed.json').read_bytes())
    assert cod['design']==sha(X/'stations.csv') and obs['templates']==sha(X/'templates.json')
    look=defaultdict(lambda:defaultdict(list))
    for v in rows(X/'stations.csv'):look[v['g']][v['condition']].append(v)
    data=[];times=[];pre=[]
    for g in graphs:
        start=tms()
        dest=X/'templates'/f'{g}.npz';src=X/'measured'/f'{g}.npz'
        assert sha(dest)==cod['templates'][g] and sha(src)==obs['measured'][g]
        with np.load(dest,allow_pickle=False) as f:x={k:f[k] for k in f.files}
        with np.load(src,allow_pickle=False) as y,np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
            assert set(y.files)=={'row','U','delta_ue'}
            assert np.array_equal(y['row'],f['row']) and np.array_equal(y['U'],x['U'])
            for k in ['nodes','ids','rho','sigma']:assert np.array_equal(f[k],x[k])
            x.update(T=f['T'],delta=f['delta'],delta_ue=y['delta_ue'],row=f['row'])
        loaded=tms()-start
        for c,items in look[g].items():
            t=tms()
            tem,delta,nz,ne=axview(x,items)
            pre.append(dict(g=g,condition=c,load_ms=loaded,view_ms=tms()-t))
            for j,row in enumerate(x['row']):
                one=dict(delta=delta[j],valid=np.ones_like(delta[j],dtype=bool),sd=tem['scale'],loads=('C06','WX'),nodes=tem['physical_ids'])
                results,ms=estimate_one(tem,one)
                for name,v in results.items():
                    fields=dict(g=g,row=row,condition=c,method=name)
                    data.append(dict(**fields,n_candidates=len(x['ids']),Z=nz,axial=ne,current=2*(nz+ne),baseline=2*(nz+ne),**v))
                    times.append(dict(**fields,ms=ms[name]))
            del tem
        del x
    assert len(data)==38400
    table(X/'proposal.csv',data)
    table(log/'timing.csv',times);table(log/'preparation.csv',pre)
    dump(X/'submitted.json',dict(count=len(data),sha256=sha(X/'proposal.csv'),observed=sha(X/'observed.json'),inference=sha(X/'infer.py'),
        estimator=sha(R/'estimate.py'),plan=sha(X/'plan.md')))
    print('candidates filed',len(data))
