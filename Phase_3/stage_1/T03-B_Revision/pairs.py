"""Joint inverse, unknown 0, 1 or 2 losses. Same bounded rank-two solver for each shortlist."""
from driver import *
from core import *
from single import requests,table_rows
from fem import Model
from sparse_methods import lasso,ard,pursuit
import ast
def frozen_joint():
    import numpy as np
    src=pin_a('advanced.py')
    tree=ast.parse(src.read_text(encoding='utf-8-sig'))
    names=['combine','dot','predict','grid','joint']
    mod=ast.Module(body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names],type_ignores=[])
    assert [s.name for s in mod.body]==names
    def need(q,v):assert q,v
    scope=dict(np=np,need=need,TOL=1.e-7,LOOP=cfg['joint_cycles'])
    exec(compile(mod,str(src),'exec'),scope)
    return scope['combine'],scope['joint'],scope['predict']
combine,joint,predict=frozen_joint()
def allpairs(k):
    return k[np.column_stack(np.triu_indices(len(k),1))]
def screens(model,t,a,y,sc):
    x=model.x;rho=x['rho']
    tic=clock()
    simple=simple10(t,y,rho)
    yield 'Simple',simple,allpairs(simple),duration(tic),dict(scans=1)
    tic=clock()
    b=t@y;c,d,g,u=project(a,b,rho)
    merit=-np.linalg.norm(y-c[:,None]*t,axis=1)
    tol=1e-7+1e-10*np.linalg.norm(y)
    profile=groups(merit,10,tol)[0]
    cp=duration(tic)
    yield 'Profile',profile,allpairs(profile),cp,dict(scans=1)
    tic=clock()
    anchors=groups(merit,5,tol)[0]
    small,large=pursuit(t,y,model,sc,profile,anchors,c)
    ct=cp+duration(tic)
    yield 'OMP10',small,allpairs(small),ct,dict(scans=1+len(anchors))
    yield 'OMP45',np.unique(large) if len(large) else profile,large,ct,dict(scans=1+len(anchors))
    for method,fn in [('L1',lasso),('ARD',ard)]:
        tic=clock();ids,meta=fn(t,y,a,t@y,rho)
        yield method,ids,allpairs(ids),duration(tic),meta
def joint_menu(x,t,y,sc,fac,me,idx,ab,prep,meta):
    ids=x['member_ids'];k=len(idx);nobs=len(y)
    assert len(ab)<=45 and len(np.unique(idx))==k and (not len(ab) or set(ab.flatten())<=set(idx))
    assert len({tuple(sorted(z)) for z in ab})==len(ab)
    tic=clock()
    q=refit(x,me,t,y,idx)
    single=q['score']
    tol=1.e-7+1.e-10*np.linalg.norm(y);gain=-1e100;good=False
    tail=sexp(','.join(ids[p]) for p in ab)
    explain=dict(best_pair='',both_d='',pair_gain='',single_gain=single,second_gain='',positive=int(good),pair_group=0)
    if len(ab):
        data=combine(x,fac,ab,sc)
        r,ds=joint(y,data)
        assert np.isfinite(r).all() and np.isfinite(ds).all()
        first=np.argmin(r);sel=r<=r[first]+tol;cnt=int(sum(sel));gain=y@y-r[first]**2
        good=np.all(ds[sel]>1.e-8)
        explain=dict(best_pair=sexp(ids[ab[first]]),both_d=sexp(ds[first]),pair_gain=gain,single_gain=single,
            second_gain=gain-single,positive=int(good),pair_group=cnt)
    actual=duration(tic)
    out=[]
    for suffix,tau in [('B',np.log(nobs)+2.*np.log(10.)),('N',np.log(nobs)),('A',2.)]:
        when=clock()
        z={**q,**explain,'method':'J'+me+'_'+suffix,'pair_first':'','pair_rates':'','pair_count':len(ab),
           'penalty':tau,'pair_set':tail,'screen_ms':prep,'joint_ms':actual,**meta}
        if good and gain-tau>single:
            union=np.unique(ab[sel])
            z.update(group_n=1 if cnt==1 else min(cnt,3) if len(union)<=3 else 4,
                     first='',rate='',top='',amplitudes='',tol_ok=1,score=gain-tau)
            if cnt==1:
                z.update(top=sexp(ids[ab[first]]),amplitudes=sexp(ds[first]),pair_first=sexp(ids[ab[first]]),pair_rates=sexp(ds[first]))
            elif len(union)<=3:z.update(top=sexp(ids[union]))
        z.update(ms=prep+actual+duration(when))
        out.append(z)
    return out
def exam(x,model,fac):
    m=len(x['T'])
    test=np.array([[0,m-1],[m//3,m//2],[2,m-3]])
    rates=np.array([[.1,.25],[.37,.28],[.79,.47]])
    pack=combine(x,fac,test,np.ones(2))
    y=predict(pack,rates[:,0]/(1-pack[4]*rates[:,0]),rates[:,1]/(1-pack[5]*rates[:,1]))
    err=max(np.max(abs(z-model.direct(p,d).ravel())) for z,p,d in zip(y,test,rates))
    assert err<1e-7,err
    return err
def main():
    verify=job=='verify_pair'
    req=requests();out=[];cost=[];failed=0
    files='run.py core.py single.py fem.py pairs.py sparse_methods.py config.json plan.md pair_spec.md'
    digest=code(files)
    if verify:
        receipt=obj('pred/pair.json');validate(receipt['source'])
        assert sha('pred/pair.csv')==receipt['sha']
        comp={(r['g'],int(r['row']),r['method']):r for r in read('pred/pair.csv') if int(r['row'])==min(req[r['g']])}
    for g in split:
        tic=clock();x=graph(g);v=load_y(g,x);model=Model(x,True)
        fac=(model.k,model.H,model.V,model.N)
        lookup={tuple(sc):signal(x,np.sqrt(2.)*sc) for sc in (x['sigma'],np.array([.01,.01]))}
        prep=duration(tic);e=exam(x,model,fac)
        tic=clock();worst=0;bad=0
        for j in ([min(req[g])] if verify else req[g]):
            y,sc=obs(v,j);t,a=lookup[tuple(v['sigma_mm'][j])]
            for method,idx,ab,ms,meta in screens(model,t,a,y,sc):
                if method=='L1':
                    worst=max(worst,meta['kkt'])
                    if not meta['converged']:bad+=1
                cohort=attach(joint_menu(x,t,y,sc,fac,method,idx,ab,ms,meta),g,j)
                if verify:
                    for z in cohort:
                        p=comp[g,j,z['method']]
                        for k,val in p.items():
                            if k not in ['ms','screen_ms','joint_ms']:assert val==str(z.get(k,'')),(g,j,k)
                out.extend(cohort)
        cost.append(dict(g=g,n=len(req[g]),prep_ms=prep,max_direct_error_mm=e,solves=3,compute_ms=duration(tic),
                         max_kkt=worst,l1_limit=bad))
        failed+=bad
        print(g,len(out),round(cost[-1]['compute_ms']/1.e3,1),bad,flush=True)
        del model,fac
    assert len(out)==(55 if verify else 3561)*18
    if verify:return dict(replayed=len(out),direct=165)
    assert digest==code(files)
    table('pred/pair.csv',out,table_rows(out));table('pred/pair_cost.csv',cost)
    info=dict(rows=len(out),source=digest,solver=sha(pin_a('advanced.py')),sha=sha('pred/pair.csv'),time=now(),
              direct=165,max_direct=max(q['max_direct_error_mm'] for q in cost),l1_limit=failed)
    dump('pred/pair.json',info)
    return info
