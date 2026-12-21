"""Create the logical grid using only stored C06 labels and archived S heads."""
from cross14 import *
from itertools import product

def main():
    manifest,tags=history()
    models=heads()
    roster=read(C/'roster.csv')
    assert len(roster)==9 and sorted(a['tag'] for a in roster)==tags
    assert set((r['family'],r['scale']) for r in roster)==set(product(('F1','C1','C2'),('S1','S3','S5')))
    assert len(set(r['parent'] for r in roster))==9
    points=index((a for a in read(R/'point_keys.csv') if a['load']=='P01'),'tag')
    variants=index((a for a in read(C/'variants.csv') if a['condition']=='support'),'tag')
    loads=index((a for a in read(C/'loads.csv') if a['condition']=='support' and a['key']=='C06'),'tag')
    pairs=index((a for a in read(D/'condition_pairs.csv') if a['condition']=='support' and a['phase']=='fixed' and a['key']=='C06'),'tag','seed')
    orig=index((a for a in read(C/'original_scores.csv') if a['key']=='C06'),'tag','seed')
    assert len(points)==len(variants)==len(loads)==9 and len(pairs)==len(orig)==27
    result=[];originals=[];checks=[];critical=[];receipts=[]
    for r in roster:
        t=r['tag'];p=points[t,];v=variants[t,]
        x0,Y0,ids,x,F,Y,G,d,archive=tag_data(r,p,v,loads[t,],manifest)
        L=b.features(x,F)
        k=x['E_Pa']*x['area_m2']/x['length_m']
        # Only a sparse operator application. No factorization, solve or new reference.
        _,K,Kff=b.o.matrix(x,k=k)
        fixed=x['fixed'];f=x['free'];rc=int(np.searchsorted(fixed,d));j=int(p['free_col0'])
        assert fixed[rc]==x0['free'][j]==d and F[0,d]!=0
        support_Y=float(Y[2][0,rc])
        full_ref=np.zeros_like(F);full_ref[:,f]=Y[0]
        label_Rz=(K@full_ref[0])[d]-F[0,d]
        label_balance=norm(Kff@Y[0][0]-F[0,f])/norm(F[0,f])
        assert abs(label_Rz-support_Y)/max(abs(support_Y),1.)<1e-10 and label_balance<1e-10
        base={name:r[name] for name in ('tag','family','scale','parent','cohort')}
        changed=r['family']=='F1'
        receipts.append(dict(**base,node_id=r['node_id'],node0=r['node0'],dof0=d,new_fixed_row0=rc,
            original_free_row0=j,old_code=r['kind'],new_code=r['plus_kind'],
            old_factor=r['prefactor'],new_factor=r['plus_prefactor'],old_sz=r['sz'],new_sz=counts(x)[2],
            g_sz=G['g'][11],g_sx=G['g'][12],g_moment=G['g'][13],P01=1,order_match=1,free_sha=v['dof_sha'],
            stiffness_sha=v['stiffness_sha'],variant_sha=v['sha256'],force_sha=r['force_C06'],Fz_N=F[0,d],
            FE_Rz_N=support_Y,FE_Rz_diff_N=abs(label_Rz-support_Y),FE_balance=label_balance))
        for seed,w in models.items():
            ref=pairs.pop((t,str(seed))); old=orig.pop((t,str(seed)))
            assert ref['parent']==r['parent']==old['parent'] and ref['support_node']==r['node_id']
            assert ref['step']=='20000' and ref['distribution']=='S' and ref['state']=='H'
            assert ref['force_sha']==r['force_C06'] and ref['common']=='1' and ref['new_failure']=='0'
            assert float(ref['support_FE_Rz'])==support_Y and float(ref['support_Fz'])==F[0,d]
            meta=dict(**base,seed=seed,key='C06',step=20000,node_id=r['node_id'],added_dof0=d)
            prior=archive['original'][seed]
            mo,_,_=score(x0,ids,F,Y0,prior)
            assert compare_ref(mo,old)<1e-10 and abs(mo['E']-float(ref['original_E']))<1e-10
            assert prior[0][0,j]==float(ref['prior_pred_uz']) and Y0[0][0,j]==float(ref['prior_FE_uz'])
            originals.append(dict(**meta,original_code=r['kind'],original_prefactor=r['prefactor'],prior_FE_uz_m=Y0[0][0,j],
                prior_pred_uz_m=prior[0][0,j],**mo))
            cells={}
            for cell in CELLS:
                H=switch(G,r,cell)
                P,gg,lg,err,raw=predict(x,F,H,w,L)
                m,crit,signed=score(x,ids,F,Y,P)
                rz=float(P[2][0,rc])
                diagnostic=abs(float(raw[0,rc])-F[0,d]-rz)
                assert diagnostic<1e-6,(t,seed,cell,diagnostic)
                # Independent sparse operator vs 03's endpoint-based free residual.
                res=norm(Kff@P[0][0]-F[0,f])/norm(F[0,f])
                bal=abs(res-m['equil'])/max(1.,m['equil'])
                assert bal<=1e-10
                duplicate='' if changed or cell=='NN' else 'NN'
                row=dict(**meta,cell=cell,type_source=cell[0],factor_source=cell[1],type_code=code(H),
                         U_factor=float(r['prefactor'] if cell[1]=='O' else r['plus_prefactor']),
                         effective_change=int(changed),duplicate_of=duplicate,canonical=duplicate or cell,
                         formal=int(cell=='NN'),valid=1,common=1,new_fail=0,**m,support_Fz_N=F[0,d],
                         support_FE_Rz_N=support_Y,support_pred_Rz_N=rz,support_signed_error_N=rz-support_Y,
                         support_abs_error_N=abs(rz-support_Y),global_gate_sha=b.digest(gg),
                         local_gate_sha=b.digest(lg),manual_rel=err,free_cross_rel=bal,Rz_offset_diff_N=diagnostic)
                cells[cell]=(P,gg,lg,row)
                if not duplicate:
                    critical.extend(dict(tag=t,seed=seed,cell=cell,key='C06',member_id=ids['member_ids'][q],
                        FE_N=Y[1][0,q],pred_N=P[1][0,q],signed_error_N=z) for q,z in zip(crit,signed))
            P,gg,lg,nn=cells['NN']
            replay=diff(P,archive['support'][seed])
            err=compare_ref(nn,ref);rzdiff=abs(nn['support_pred_Rz_N']-float(ref['support_pred_Rz']))
            assert replay<=1e-10 and err<=1e-10 and rzdiff<1e-6,(t,seed,replay,err,rzdiff)
            for kind in 'NO':
                # Only changing the global U coefficient leaves the direct N/R vectors untouched.
                pn,gn,ln,_=cells[kind+'N'];po,go,lo,_=cells[kind+'O']
                assert np.array_equal(gn,go) and np.array_equal(ln,lo)
                assert all(np.array_equal(pn[i],po[i]) for i in (1,2))
                assert (not np.array_equal(pn[0],po[0]))==changed
            for factor in 'NO':
                _,gn,ln,_=cells['N'+factor];_,go,lo,_=cells['O'+factor]
                assert (not np.array_equal(gn,go))==changed and (not np.array_equal(ln,lo))==changed
            if not changed:
                assert all(np.array_equal(a,c) for V,_,_,_ in cells.values() for a,c in zip(P,V))
            checks.append(dict(**meta,replay_relative=replay,score_max_abs=err,Rz_abs_N=rzdiff,
                global_gate_L2=norm(gg-cells['ON'][1]),local_gate_L2=norm(lg-cells['ON'][2]),
                factor_only_N_identical=1,factor_only_R_identical=1,distinct_cells=4 if changed else 1,
                unchanged_fourway='' if changed else 1))
            result.extend(item[3] for item in cells.values())
        print(t,'verified',counts(x),r['kind'],r['plus_kind'],flush=True)
    assert not orig and not pairs
    assert len(index(result,'tag','key','seed','cell'))==108
    assert len(checks)==len(originals)==27 and len(receipts)==9
    assert sum(bool(r['duplicate_of']) for r in result)==54
    files=['point_keys.csv','../02/view02.py','../02/views/dev/catalog.json',
           '../03/model03.py','../03/score03.py','../../stage_2/03/ops.py',
           '../04/direct_heads.csv','../04/condition_pairs.csv','../04/review/EXPERIMENT_AUDIT.md']
    files+=['../04/condition/'+name for name in ('plan.json','plan_addendum.json','roster.csv',
            'variants.csv','loads.csv','threshold.csv','original_scores.csv','summary.csv','score43.py')]
    files+=[f'../03/runs/B11_{s}.npz' for s in SEEDS]
    for t in tags:
        files.append(f'../04/condition/data/{t}_support.npz')
        files.extend(f'../04/condition/predictions/{t}_{name}.npz' for name in ('original','support'))
    dump(HERE/'inputs.json',dict(task='01.4A',keys=['C06'],tags=tags,python=sys.version.split()[0],
        numpy=np.__version__,seeds=SEEDS,step=20000,index0=199,precision='float64',
        type_then_factor=CELLS,hashes={k:sha(R/k) for k in files}))
    table(R/'support_cross.csv',result);table(HERE/'original.csv',originals)
    table(HERE/'checks.csv',checks);table(HERE/'inputs.csv',receipts)
    table(HERE/'critical.csv.gz',critical)
    print('max replay',max(r['replay_relative'] for r in checks),max(r['score_max_abs'] for r in checks))
if __name__=='__main__':main()
