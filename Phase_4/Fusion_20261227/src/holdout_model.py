"""Third survey challenge. Report original failure before a separate matched subgraph experiment.
No coordinates or trace segments are imputed. The 7-node variant is exploratory.
"""
from geometry import *
from patch_model import get_model
from secant import compare
def apply_holdout():
    first=get_model('22',False)
    admitted={int(v['edge']) for v in read(R/'edges24.csv') if int(v['admit'])}
    eligible={int(v['node']) for v in read(R/'nodes24.csv') if np.isfinite(float(v['x']))}
    ids=sorted(set(first['ids'])&eligible)
    missing=sorted(set(first['edges'])-admitted)
    fails=sorted(set(first['ids'])-set(ids))
    info=dict(design_edges=first['edges'],unqualified=missing,unlocated=fails,
              complete=not (missing or fails),common_nodes=ids)
    print('full graph',info)
    assert missing==[10] and fails==[5]
    assert ids==[1,2,3,4,6,7,9]
    rows=[];stats=[];lengths=[]
    for soft in [False,True]:
        a,b,m=[get_model(t,soft,subset=ids) for t in ['22','23','24']]
        assert set(m['edges'])<=admitted
        info.update(common_edges=m['edges'],reference='3 to 4, z cross 9 - mean(1,2); origin 4',status='FAIL original completeness; exploratory common graph only')
        if not soft:
            for j,eid in enumerate(a['edges']):
                lengths.append(dict(edge=eid,L22=a['L'][j],L23=b['L'][j],L24=m['L'][j],gap23=b['L'][j]-a['L'][j],gap24=m['L'][j]-a['L'][j]))
        ref=b['u'][:,:2]-a['u'][:,:2];v=m['u'][:,:2]-a['u'][:,:2]
        coeff=(ref*v).sum()/(ref*ref).sum()
        xyz=b['xyz']-a['xyz'];x=m['xyz']-a['xyz']
        stats.append(dict(soft=int(soft),geom_cos=(xyz*x).sum()/np.linalg.norm(xyz)/np.linalg.norm(x),max_abs_mm=max(abs(m['L']-a['L']))*1000,med_abs_mm=np.median(abs(m['L']-a['L']))*1000,response_cos=(ref*v).sum()/np.linalg.norm(v)/np.linalg.norm(ref),slope=coeff,retain_ratio=np.linalg.norm(v-coeff*ref)/np.linalg.norm(v),cond=m['cond']))
        q,_=compare(soft,external=m['xyz'],subset=ids)
        rows+=q
    print(stats)
    save('holdout_mechanics.csv',rows);save('holdout_map.csv',stats)
    save('holdout_lengths.csv',lengths);report('third_graph.json',info)
    for a in rows:print(a['mode'],a['soft'],*(round(a[k],5)for k in ['FA','H_write','H_filtered_write','H_reject','hit3','correct_write','wrong_write','RMS_after_um']))
if __name__=='__main__':
    if (W/'patch24.npy').exists():extract('24')
    apply_holdout()

