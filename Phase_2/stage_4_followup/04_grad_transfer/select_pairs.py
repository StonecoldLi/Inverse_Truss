"""Geometric selection from the nine published C06 observation rows; no response or sensitivity used."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
from scipy.sparse.csgraph import dijkstra
def select():
    dev=view('dev');rows=[];coverage=[]
    rng=np.random.default_rng(271204)
    for r in read(DEV/'grad_coordinates.csv'):
        if r['channel']!='u':continue
        t=r['tag'];x=dev.inputs(t,['C06']);ids=dev.ids(t);n=len(x['xyz_m'])
        m=int(r['target_row']);obs=int(r['target_id']);src=x['free'][m]//3
        assert int(ids['node_ids'][src])==obs and x['free'][m]%3==2
        i,j=x['connectivity'].T
        D=dijkstra(sp.csr_matrix((np.ones(len(i)),(i,j)),shape=(n,n)),directed=False,indices=src,unweighted=True)
        d=np.minimum(D[i],D[j]);mids=ids['member_ids'].astype('int64')
        # Exclude the historical exception from the random draw, keep it separately.
        def record(a,b,key,h):
            assert abs(x['length_m'][a]-x['length_m'][b])<2e-9
            assert x['area_m2'][a]==x['area_m2'][b] and x['E_Pa'][a]==x['E_Pa'][b]
            assert x['member_role'][a]==x['member_role'][b]
            rows.append(dict(tag=t,obs=obs,target_row=m,range=key,pair=h,id1=mids[a],id2=mids[b],
                hops1=int(d[a]),hops2=int(d[b]),role=x['member_role'][a],L1_m=x['length_m'][a],L2_m=x['length_m'][b],
                EA_N=x['E_Pa'][a]*x['area_m2'][a],d=.1,load='C06'))
        for key,ok in [('near',d<4),('far',d>=4)]:
            if t=='dev_F1_S3_01':ok&=~np.isin(mids,[1743,1742])
            buckets=defaultdict(list)
            for e in np.flatnonzero(ok):
                u=(str(x['member_role'][e]),round(x['length_m'][e],9),x['area_m2'][e],x['E_Pa'][e])
                buckets[u].append(e)
            byrole=defaultdict(list)
            for group,idx in sorted(buckets.items()):
                rng.shuffle(idx)
                byrole[group[0]].extend(zip(idx[::2],idx[1::2]))
            cnt=0;total=0
            for role in sorted(byrole):
                pool=byrole[role];total+=len(pool)
                rng.shuffle(pool)
                for a,b in pool[:2]:
                    cnt+=1;record(a,b,key,cnt)
            coverage.append(dict(tag=t,range=key,bars=int(ok.sum()),possible_disjoint=total,chosen_pairs=cnt,
                 upper=min(2,len(byrole['upper_chord'])),lower=min(2,len(byrole['lower_chord'])),web=min(2,len(byrole['web']))))
        if t=='dev_F1_S3_01':
            a,b=[np.flatnonzero(mids==v)[0] for v in [1743,1742]]
            assert min(d[a],d[b])>=4
            record(a,b,'history',0)
    return rows,coverage
if __name__=='__main__':
    r,c=select();table(GRAD/'pairs.csv',r);table(GRAD/'selection.csv',c)
    dump(GRAD/'design.json',dict(seed=271204,chosen_pairs=len(r)-1,exceptions=1,hash=sha(GRAD/'pairs.csv'),
        near='min end distance <4',far='min end distance >=4',relative_floor_m=1e-12,fold=.1,load='C06',
        distinct_tolerance='max(1e-12 m, 1e-8 times max absolute pair increment)',
        trigger='separates >half of FE-distinct distant pairs and passes D with positive lower bootstrap bound, no protected worsening, M derivative median >0.30 or median cosine <0.90'))
    print('pairs',len(r)-1,'exception',r[-1] if r[-1]['range']=='history' else next(j for j in r if j['range']=='history'))
    print(c)
