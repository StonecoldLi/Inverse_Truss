"""Recount each single-rod decision and summarize by graph, retaining misses."""
from common import *
def main():
    meta=read(R/'transfer_qa.csv');rows=read(R/'transfer_summary.csv')
    assert len(meta)==11 and all(int(q['valid'])==1 for q in meta)
    by={(r['graph'],r['group'],r['policy']):r for r in rows}
    tags=[r['graph'] for r in meta]
    assert len(by)==len(rows)==11*5*7
    main=[]
    for q in meta:
        tag=q['graph'];z=np.load(R/'transfer'/(tag+'.npz'));x=z['cases']
        assert x.shape==(7*9*int(q['n_active']),19)
        for i,rule in enumerate(z['policies']):
            a=x[x[:,0]==i]
            if i==0:base=a
            assert np.array_equal(a[:,1:8],base[:,1:8])
            assert np.array_equal((a[:,8]>0)&((a[:,8]!=a[:,2])|(a[:,1]!=a[:,7])),a[:,11])
            for key,mask in [('M',a[:,2]==1),('B+BM',a[:,2]>1),('all',a[:,2]>0)]:
                r=by[tag,key,rule];t=a[mask];u=t[:,13:16].mean(1);nf=t[:,16:19].mean(1)
                assert abs(u.mean()-float(r['u_error']))<1e-9 and abs(nf.mean()-float(r['n_error']))<1e-8
                assert (u>base[mask,13:16].mean(1)+1e-7).sum()==int(r['u_worse'])
                assert ((t[:,8]>0).sum()==int(r['named'])and t[:,11].sum()==int(r['wrong']))
                if rule in ('guard','keep0')and t[:,10].sum():
                    assert (t[t[:,10]>0,13:]-base[mask][t[:,10]>0,13:]).max()<1e-5
        row=dict(graph=tag,n_bars=q['n'],active=q['n_active'],scale=q['scale'])
        h=by[tag,'B+BM','guard']
        row.update(N=h['n'],nH=h['nH'],false_screen=h['false_screen'],hit3=float(h['hit'])/float(h['n']),guard_updates=h['applied'],guard_covered=h['cover'],guard_wrong_member=h['bad_member'])
        for rule in z['policies']:
            v=by[tag,'B+BM',rule]
            for s in ('u_error','n_error','u_worse','n_worse','named','wrong'):
                row[rule+'_'+s]=v[s]
        main.append(row)
    save('transfer_graphs.csv',main)
    allrows=[]
    for group in ['B+BM','M','B','BM','all']:
        for rule in z['policies']:
            def col(key,nm=rule):return np.array([float(by[t,group,nm][key])for t in tags])
            row=dict(group=group,policy=rule,graphs=len(tags),**{k:int(col(k).sum())for k in ['n','nH','false_screen','hit','screen','named','wrong','applied','cover','bad_member','u_worse','n_worse','u_any_worse','n_any_worse']})
            row['false_rate']=row['false_screen']/row['nH']
            row['error_if_named']=row['wrong']/max(row['named'],1)
            row['hit_fraction']=row['hit']/row['n']
            for k in ['u','n']:
                a=col(k+'_error');b=col(k+'_base')
                row.update({k+'_rel_by_graph':np.mean(a/b),k+'_base_avg':np.mean(b),k+'_error_avg':np.mean(a),k+'_worst_increase':np.max(col(k+'_max_increase'))})
                for l in ['hard','mean','median']:
                    row[k+'_less_error_vs_'+l]=int((a<col(k+'_error',l)-1e-9).sum())
                    row[k+'_less_worse_vs_'+l]=int((col(k+'_worse')<col(k+'_worse',l)).sum())
            allrows.append(row)
            if group in ['B+BM','M']:print(group,rule,*[round(row[k],5)for k in ('n','named','wrong','applied','cover','u_worse','n_worse','u_rel_by_graph','n_rel_by_graph','u_less_error_vs_hard','u_less_worse_vs_mean','u_error_avg')])
    save('transfer_totals.csv',allrows)
    for k in ['n','n_active','test_total']:print(k,sum(int(a[k]) for a in meta))
if __name__=='__main__':
    main()
    # During a staged replay, the current solver grids let us repeat the interpolation check.
    if OUT!=BASE and len(list((W/'transfer').glob('*.npz')))==11:
        from amplitude_transfer import main as amplitude_check
        amplitude_check()

