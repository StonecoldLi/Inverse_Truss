"""Targeted tests of geometry and fixed-load assumptions. All reference solves reassembled."""
from bridge import *
from endpoint import modes
def run(dest):
    assert_fresh(dest)
    res=[]
    x=bridge('G49')
    for bar,node in [(4,2),(6,3)]:
        w=bar-1;I=[w];d=np.array([.10])
        for shift in [0,.1,1.,10.]:
            p=x['xyz_m'].copy();p[node-1,0]+=shift*1.e-3
            lengths=norm(p[x['connectivity'][:,0]]-p[x['connectivity'][:,1]],axis=1)
            if shift==0:
                assert abs(lengths-x['length_m']).max()<1.e-12
                lengths=x['length_m']
            z=dict(x,xyz_m=p,length_m=lengths)
            m=modes(z);F=z['F']
            y,s=exact(z,return_lu=True)
            f=z['free'];obs=stations(z,'G49')
            for mode in (['M','G'] if shift==0 else ['M']):
                df=np.zeros_like(F)
                if mode=='G':df[0]=source(z,np.array(I),d)
                delta,target,_=refactor_change(z,F,*s[:3],y,I,d,df)
                idx=f//3==node-1
                assert idx.sum()==3 and not idx[obs].any()
                for j,key in enumerate(z['keys']):
                    if mode=='G' and j>0:continue
                    v=delta[0][j]*1.e6
                    res.append(dict(g='G49',member=bar,node=node,move_mm=shift,fold=.1,mode=mode,load=key,
                              exact_geometric=int(w in m.bars),both=int(w in m.bars[m.both]),
                              max_dF_N=max(abs(df[j])),max_u_local_um=max(abs(v[idx])),
                              max_u_else_um=max(abs(v[~idx])),obs_norm_um=norm(v[obs]),
                              max_N_N=max(abs(delta[1][j])),max_R_N=max(abs(delta[2][j]))))
    table(dest/'limits.csv',res)
    print('computed',len(res))
    provenance(dest/'environment.json',[__file__,ENGINE/'endpoint.py',BRIDGE/'index.csv'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)

