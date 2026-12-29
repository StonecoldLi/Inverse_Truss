"""Permanent numerical and invalid-input checks. No writes unless --publish is specified."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forward import *
import copy
JOBS=[
    ('dev_F1_S3_01','feM','fe',1743,'M',11),('dev_F1_S3_01','feG','fe',1743,'G',11),
    ('dev_F1_S3_01','healthy','fe',None,'M',11),('dev_F1_S3_01','gnn','gnn',None,'M',11),
    ('dev_F1_S3_01','v64','v64',None,'M',11),('dev_F1_S3_01','learned','learned',None,'M',11),
    ('dev_C1_S1_01','cylinder','fe',None,'M',11),('dev_C2_S3_01','curved','v64',None,'M',11),
    ('dev_F1_S5_02','miss854','gnn',None,'M',47),('mst625','mst','fe',None,'M',11),
    ('box05_1_primary','box','fe',None,'M',11),('box05_1_primary','box_gnn','gnn',None,'M',11)]
def checks():
    rows=[]
    for name,folder,method,member,mode,seed in JOBS:
        src=DEMO/(name+'.json');out=DEMO/folder
        if '--publish' in sys.argv and not out.exists():
            job(src,out,method,seed,member,.10 if member else None,mode,True)
        info=jread(out/'summary.json')
        assert info['source']==src.name and sha(src)==info['input_sha256'] and info['method']==method and info['checked_FE']
        base=parse(src);c=change(base,member,.10,mode) if member else base
        y=load(out/'fields.npz');ref=exact(c.actual());pres=[y[k] for k in ('u_free_m','N_tension_N','R_fixed_N')]
        fresh=[v for v in solve(c.actual(),method,weights(method,seed))]
        e=max(relative(a,b,f) for a,b,f in zip(fresh,pres,FLOOR));assert e<1e-9
        scores=numeric(ref,pres)
        assert abs(scores['E'].mean()-info['mean_E'])<1.e-10 and int(scores['joint'].sum())==info['joint_hits']
        # Independently decode all control labels including missing signs.
        env=read(out/'envelopes.csv')
        assert len(env)==2*len(c.ids['member_ids'])
        n=len(c.x['area_m2'])
        for k,sgn in enumerate([1,-1]):
            for j,row in enumerate(env[k*n:(k+1)*n]):
                v=sgn*pres[1][:,j]/1000;idx=v.argmax()
                assert int(row['member'])==c.ids['member_ids'][j] and row['control']==(c.names[idx] if v[idx]>0 else '')
                assert abs(float(row['envelope_kN'])-max(0,v[idx]))<1e-8
                u=sgn*ref[1][:,j]/1000
                if u.max()>0:
                    assert abs(float(row['loss_kN'])-u.max()+u[idx])<1e-7
        if member:
            old=exact(base.actual());prediction=[y[k] for k in ['delta_u_m','delta_N_N','delta_R_N']]
            gaps=[norm(u-v-(p-q))/max(1e-12,norm(u)) for u,v,p,q in zip(ref,old,prediction,[0.]*3)]
            assert max(gaps)<1e-8
            node=np.flatnonzero(c.ids['node_ids']==127)[0];q=np.flatnonzero(c.x['free']==3*node+2)[0]
            expected=-.6171878978787928 if mode=='M' else -.616356
            assert abs(1e3*prediction[0][5,q]-expected)<1e-6
        if folder=='miss854':
            r=next(r for r in env if r['member']=='854' and r['sense']=='C')
            assert abs(float(r['loss_kN'])-117.26339628)<1e-6 and r['control']=='C24' and r['FE_argmax']=='C02'
        rows.append(dict(case=folder,source=name,method=method,seed=info['seed'],inputs=info['basis'],outputs=info['cases'],
            checks=info['joint_hits'],E=info['mean_E'],direct_vs_combined=e,domain_flags='|'.join(info['domain_flags']),
            priority=info['priority_count'],pressure_loss_max_kN=info['max_signed_loss_kN']['C']))
    return rows
def negative():
    a=jread(DEMO/'box05_1_primary.json');cases=[]
    def expect(name,fn):
        try:fn()
        except (ValueError,RuntimeError,KeyError,np.linalg.LinAlgError) as e:
            cases.append(dict(test=name,rejected=True,reason=str(e)));return
        raise AssertionError(name)
    for name,field,j,k,v in [('duplicate_node','nodes',0,0,a['nodes'][1][0]),('fix_mask','nodes',0,4,2),('missing_node','bars',0,1,999999),
        ('negative_modulus','bars',0,3,-1.),('missing_area','bars',1,4,0.),('nonfinite','nodes',1,2,np.nan),
        ('self_edge','bars',0,1,a['bars'][0][2]),('duplicate_bar','bars',0,0,a['bars'][1][0])]:
        b=copy.deepcopy(a);b[field][j][k]=v;expect(name,lambda:decode(b))
    for key,v in [('complete_forces',False),('units','mm,kN'),('coefficients',[[1]]),('basic_names',['x','x'])]:
        expect(key,lambda:decode(dict(a,**{key:v})))
    c=decode(a)
    expect('gravity_incomplete',lambda:change(c,1,.1,'G'))
    expect('unknown_member',lambda:change(c,99999,.1,'M'))
    expect('drop_limit',lambda:change(c,1,1.0,'M'))
    expect('no_grid_basis',lambda:solve(c.x,'v64',None))
    b=copy.deepcopy(a)
    for n in b['nodes']:n[4:]=[0,0,0]
    b['nodes'][0][4]=1
    expect('unstable',lambda:LinearFE(decode(b).x))
    return cases
def probe():
    c=parse(DEMO/'dev_C1_S1_01.json');x=c.x
    # Reorder nodes, bars and endpoints while retaining original ID labels.
    src=jread(DEMO/'dev_C1_S1_01.json');rng=np.random.default_rng(479)
    rng.shuffle(src['nodes']);rng.shuffle(src['bars'])
    for a in src['bars']:a[1],a[2]=a[2],a[1]
    cc=decode(src);d=cc.x
    def mapped(x,n,f,a):
        u=np.zeros((a.shape[0],x['xyz_m'].size));u[:,x[f]]=a
        return u.reshape(len(a),-1,3)[:,np.argsort(n['node_ids'])]
    stats=[]
    for method in ['fe','gnn','v4','v64','learned']:
        net=weights(method);u=solve(x,method,net);w=solve(d,method,net)
        err=[relative(mapped(x,c.ids,q,u[j]),mapped(d,cc.ids,q,w[j])) for q,j in [('free',0),('fixed',2)]]
        err+=[relative(u[1][:,np.argsort(c.ids['member_ids'])],w[1][:,np.argsort(cc.ids['member_ids'])])]
        F=np.zeros_like(x['F'][:2]);F[1,x['fixed']]=rng.standard_normal(len(x['fixed']))*1e3
        y=solve(dict(x,F=F),method,net)
        residual=max(abs(y[0]).max(),abs(y[1]).max(),abs(y[2]+F[:,x['fixed']]).max())
        assert max(err)<1.e-9 and residual<1e-9
        stats.append(dict(method=method,permutation_error=max(err),zero_fixed_load_max=residual))
    return stats
def main():
    r=checks();neg=negative();p=probe()
    if '--publish' in sys.argv:
        table(DEMO/'examples.csv',r);table(DEMO/'rejection.csv',neg);table(DEMO/'permutation.csv',p)
    print(len(r),'examples,',len(neg),'expected rejections,',len(p),'permutation checks, worst diff',max(z['permutation_error'] for z in p))
if __name__=='__main__':main()
