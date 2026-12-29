"""Reproduce the remote rank-two lower bound. Never pool independent seeds as structures."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
from scipy.sparse.csgraph import dijkstra
def projection():
    dev=view('dev');result=[];count=0
    # The coordinate directions are relative stiffness increase about zero (beta), not positive loss.
    with gzip.open(GRAD/'sensitivity.csv.gz','wt',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['tag','obs','member','hops','mode','arm','seed','metres_per_beta','fe_metres_per_beta'])
        for r in read(DEV/'grad_coordinates.csv'):
            if r['channel']!='u':continue
            t=r['tag'];x=dev.inputs(t,['C06']);ids=dev.ids(t);n=len(x['xyz_m'])
            m=int(r['target_row']);obs=int(r['target_id']);src=x['free'][m]//3
            i,j=x['connectivity'].T
            D=dijkstra(sp.csr_matrix((np.ones(len(i)),(i,j)),shape=(n,n)),directed=False,indices=src,unweighted=True)
            d=np.minimum(D[i],D[j]).astype(int)
            far=d>=4;EA=x['area_m2']*x['E_Pa'];k=EA/x['length_m']
            A=np.c_[EA[far],k[far]];A/=norm(A,axis=0)
            U,s,_=np.linalg.svd(A,full_matrices=False);Q=U[:,s>1e-12*s[0]]
            V=load(GRAD/'graphs'/t/'vectors.npz')
            assert np.array_equal(V.pop('ids'),ids['member_ids'].astype(int))
            for key,g in V.items():
                a,seed,mode=key.rsplit('_',2);fe=V['FE_0_'+mode];v=g[far]
                w.writerows((t,obs,int(mk),int(h),mode,a,seed,y,ref) for mk,h,y,ref in zip(ids['member_ids'],d,g,fe))
                count+=len(g)
                lost=v-Q@(Q.T@v)
                result.append(dict(tag=t,obs=obs,rank=Q.shape[1],far=int(far.sum()),bars=len(i),mode=mode,arm=a,seed=seed,
                    orth_full=norm(lost)/norm(g),orth_far=norm(lost)/max(norm(v),1e-30),
                    far_error=norm(g[far]-fe[far])/norm(fe[far]),far_share=norm(v)/norm(g),
                    near_error=norm(g[~far]-fe[~far])/norm(fe[~far]),near_share=norm(g[~far])/norm(g)))
    table(GRAD/'far_space.csv',result)
    m0=lambda arm:[r for r in result if r['mode']=='M' and r['arm']==arm]
    v=np.median([a['orth_full'] for a in m0('FE')]);z=max(a['orth_full'] for a in m0('B11'))
    print('FE lower bound',v,'old model orthogonal residue',z,'member rows',count)
    assert abs(v-.6568)<.00006 and z<1e-10
if __name__=='__main__':projection()
