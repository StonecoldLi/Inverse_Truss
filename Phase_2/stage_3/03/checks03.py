"""Independent endpoint and balance spot checks on saved fixed weights, and readable aggregates."""
from model03 import *
from score03 import snapshots
from metrics import metric
def confirm():
    models=snapshots(True);out=[]
    for t in sample:
        x=dev.inputs(t);G=graph(x);F=x['F']
        k=x['area_m2']*x['E_Pa']/x['length_m']
        y=dev.targets(t)
        # K is used only here, after fitting and scoring. No solve.
        B,mat,_=o.matrix(x,k=k)
        old={(r['arm'],int(r['seed']),r['key']):r for r in rows(f'scores/{t}.csv') if r['mode']=='fixed'}
        keys0=['C06','S350','W400','L_patch_1','L_point_2','Y_S_4']
        idx=[evalkeys.index(q) for q in keys0];f=F[idx]
        for info,w in models:
            a=info['arm'];s=info['seed']
            pred=prediction(x,G,f,w,explicit=True)
            zero=prediction(x,G,f,w[:5])
            if len(w)>5:
                prior=prediction(x,G,f,w[:6]+[np.zeros_like(q) for q in w[6:]],explicit=True)
                assert all(np.array_equal(u,v) for u,v in zip(prior,zero))
            u=np.zeros_like(f);u[:,x['free']]=pred[0]
            internal=(mat@u.T).T
            residual=internal[:,x['free']]-f[:,x['free']]
            balance=norm(residual,axis=1)/norm(f[:,x['free']],axis=1)
            n=(B@u.T).T*k
            r=internal[:,x['fixed']]-f[:,x['fixed']]
            for j,b in enumerate(keys0):
                rec=old[a,s,b]
                assert abs(balance[j]-float(rec['equil']))<1e-9*max(1,balance[j])
                for h,q in enumerate(Q):
                    value=metric(q,y[q][idx[j]],pred[h][j])
                    e=abs(value['e']-float(rec[q]));assert e<1e-10
                    assert [value[k] for k in ('pass2','pass99','joint')]==[int(rec[q+'_'+k]) for k in ('hit2','hit99','joint')]
                out.append(dict(**meta(t),**info,key=b,balance=balance[j],balance_diff=abs(balance[j]-float(rec['equil'])),
                    constitutive_diff=abs(norm(n[j]-pred[1][j])/max(norm(n[j]),1e-6)-float(rec['constitutive'])),
                    reaction_diff=abs(norm(r[j]-pred[2][j])/max(norm(r[j]),1)-float(rec['reaction']))))
    assert max(max(r['constitutive_diff'],r['reaction_diff']) for r in out)<1e-9
    table('physics_audit.csv',out)
    print('verified',len(out))
def summarize():
    perf=rows('performance.csv')
    groups=defaultdict(list)
    for r in perf:groups[r['mode'],r['scope'],r['group'],r['arm']].append(r)
    out=[]
    for (mode,scope,group,a),rs in groups.items():
        assert len(rs)==3
        item=dict(mode=mode,scope=scope,group=group,arm=a,graphs=rs[0]['graphs'],per_seed=rs[0]['planned'],
            valid=sum(int(r['valid']) for r in rs),new_fail=sum(int(r['new_fail']) for r in rs))
        for k in list(rs[0])[10:]:
            vals=[float(r[k]) for r in rs]
            item[k]=int(sum(vals)) if k.endswith(('_near','_hit2','_hit99','_joint','_undefined_R2')) else np.mean(vals)
        out.append(item)
    table('summary.csv',out)
    out=[]
    for mode,scope,a,sign in product(['fixed','best','template_best'],['ID','large'],A,['tension','compression']):
        z=[r for r in env if (r['mode'],r['cohort'],r['arm'],r['sign'])==(mode,scope,a,sign) and int(r['eligible'])]
        out.append(dict(mode=mode,scope=scope,arm=a,sign=sign,parent_seed=len(z),hit=np.mean([int(r['control_hits'])/int(r['eligible']) for r in z]),
            MAE_N=np.mean([float(r['MAE']) for r in z]),eligible=sum(int(r['eligible']) for r in z),ties=sum(int(r['ties']) for r in z)))
    table('envelope_summary.csv',out)
if __name__=='__main__':
    env=rows('envelopes.csv')
    summarize()
    confirm()

