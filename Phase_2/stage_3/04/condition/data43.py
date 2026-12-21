"""04.3 physical checks and aligned variant responses, originals read only."""
from plan43 import *
from fe43 import solve
from load43 import rebuild
roster=index(read(HERE/'roster.csv'),'tag')
def changed(x,c,r):
    y={k:v.copy() for k,v in x.items() if k!='F'}
    p=y['xyz_m'];bars=y['connectivity']
    if c=='spacing':
        center=.5*(p[:,1].min()+p[:,1].max())
        p[:,1]=center+1.10*(p[:,1]-center)
        y['length_m']=norm(p[bars[:,1]]-p[bars[:,0]],axis=1)
        assert np.array_equal(p[:,[0,2]],x['xyz_m'][:,[0,2]])
        assert np.allclose(np.ptp(p,axis=0),np.ptp(x['xyz_m'],axis=0)*[1,1.1,1],rtol=1e-14)
    elif c=='section':
        center=.5*(p[:,0].max()+p[:,0].min())
        mid=p[bars,0].mean(1)
        low=mid<center-1.e-12 # ties at centre plane assigned to +X region
        assert 0<low.sum()<len(bars)
        y['area_m2']*=np.where(low,.85,1.15)
    elif c=='support':
        d=int(r['added_dof0'])
        y['fixed']=np.sort(np.append(x['fixed'],d))
        y['free']=x['free'][x['free']!=d]
        assert np.array_equal(y['free'],np.setdiff1d(np.arange(p.size),y['fixed']))
        assert np.array_equal(np.setdiff1d(y['fixed'],x['fixed']),[d])
    else:raise KeyError(c)
    assert {k for k in y if not np.array_equal(x[k],y[k])}==dict(
        support={'free','fixed'},section={'area_m2'},spacing={'length_m','xyz_m'})[c]
    assert len(np.unique(p,axis=0))==len(p)
    assert len(np.unique(np.sort(bars,axis=1),axis=0))==len(bars)
    return y

def gate():
    p=js(HERE/'plan.json')
    assert p['tags']==TAGS and list(TRIALS)==p['order'] and list(LOADS)==p['loads']
    for path,h in p['source'].items():assert h==sha(R/path),path

def run():
    gate()
    stability=[];loads=[];balance=[];integration=[];baseline=[];registered=[]
    for t in TAGS:
        x=original(t);r=roster[t];F=x['F']
        for i,k in enumerate(LOADS):assert hasharr(F[i])==r['force_'+k]
        parent=dict(tag=t,parent=r['parent'],family=r['family'],scale=r['scale'])
        base,ck=rebuild(t,{k:v for k,v in x.items() if k!='F'})
        integration.append(dict(tag=t,condition='original',**ck))
        truth=b.dev.targets(t,LOADS)
        ref,stab,checks=solve(x,F)
        stability.append(dict(**parent,condition='original',phase='reference',**stab))
        for i,k in enumerate(LOADS):
            baseline.append(dict(**parent,key=k,force=check(base[i],F[i],(t,k)),
                **{q:check(ref[q][i],truth[q][i],(t,k,q),floor=f) for q,f in zip(b.Q,b.o.FLOOR)},**checks[i]))
        for c in TRIALS:
            a=dict(**parent,condition=c)
            y=changed(x,c,r)
            # First solve with exactly the original full rows, including newly restrained loads.
            Y,stab,checks=solve(y,F)
            stability.append(dict(**a,phase='fixed',**stab))
            for i,k in enumerate(LOADS):balance.append(dict(**a,phase='fixed',key=k,**checks[i]))
            rebuilt,ck=rebuild(t,y)
            integration.append(dict(tag=t,condition=c,**ck))
            rows=list(LOADS);phases=['fixed']*2
            extra=[]
            for i,k in enumerate(LOADS):
                change=rel(rebuilt[i],F[i])
                is_new=change>1.e-10
                if is_new:extra.append(i)
                if c=='support':assert not is_new
                if c=='section':assert is_new==(k=='C06')
                if c=='spacing' and k=='S350':check(rebuilt[i],1.1*F[i],(c,t,k))
                d=int(r['added_dof0'])
                loads.append(dict(**a,key=k,fixed_force_sha=hasharr(F[i]),rebuild_sha=hasharr(rebuilt[i]),
                    changed=int(is_new),reload_row0=1+len(extra) if is_new else i,fixed_norm_N=norm(F[i]),
                    rebuild_norm_N=norm(rebuilt[i]),change_N=norm(rebuilt[i]-F[i]),change_rel=change,
                    fixed_constrained_N=norm(F[i,y['fixed']]),rebuild_constrained_N=norm(rebuilt[i,y['fixed']]),
                    added_support_Fz_N=F[i,d] if c=='support' else ''))
            applied=F
            if extra:
                Z,st2,ch=solve(y,rebuilt[extra])
                assert st2['min_pivot']==stab['min_pivot']
                stability.append(dict(**a,phase='rebuilt',**st2))
                for j,i in enumerate(extra):
                    rows.append(LOADS[i]);phases.append('rebuilt')
                    balance.append(dict(**a,phase='rebuilt',key=LOADS[i],**ch[j]))
                applied=np.vstack([F,rebuilt[extra]])
                Y={q:np.concatenate((Y[q],Z[q])) for q in b.Q}
            g=b.graph(y)
            code=''.join(str(int(u)) for u in g['g'][1:4])
            assert code==r['plus_kind' if c=='support' else 'kind']
            if c=='support':
                # Compare the common physical U rows. No type-code or prefactor ablation.
                u0=b.graph(x)['U'][np.searchsorted(x['free'],y['free'])]
                ratio=float(r['plus_prefactor'])/float(r['prefactor'])
                check(g['U'],ratio*u0,(t,c))
                assert abs(Y['u'][0]@Y['u'][0])>0
                d=int(r['added_dof0'])
                # Adding a zero restraint cannot raise force-work at identical loads.
                assert np.all((F[:,y['free']]*Y['u']).sum(1)<=(F[:,x['free']]*truth['u']).sum(1)+1.e-8)
            assert len(set(zip(rows,phases)))==len(rows)
            file=HERE/'data'/f'{t}_{c}.npz'
            pack(file,**y,F=applied,keys=rows,phase=phases,**Y)
            registered.append(dict(**a,kind=code,rows=len(rows),fixed=2,extra=len(extra),dof_sha=hasharr(y['free']),
                new_fixed=len(y['fixed'])-len(x['fixed']),light_bars=int((y['area_m2']<x['area_m2']).sum()),
                heavy_bars=int((y['area_m2']>x['area_m2']).sum()),stiffness_sha=hasharr(y['E_Pa']*y['area_m2']/y['length_m']),
                path=file.relative_to(HERE).as_posix(),sha256=sha(file)))
        print(t,'passed',flush=True)
    assert len(registered)==27 and len(loads)==54 and len(balance)==sum(z['rows'] for z in registered)
    for title,rs in [('original_checks',baseline),('stability',stability),('balance',balance),('loads',loads),('integration',integration),('variants',registered)]:
        table(HERE/(title+'.csv'),rs)
    print('unique variant FE rows',len(balance),'reloaded',sum(z['changed'] for z in loads))
if __name__=='__main__':run()
