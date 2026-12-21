"""Independent pilot §1.3 rational check of untruncated contact-column and local-position joins."""
from setup02 import *
from Phase_2.src.p2_schema.load_space import _gram,_exact_residual
from math import sqrt

def run():
    rows=[]
    for t,key in [('dev_C1_S1_01','L_patch_2'),('dev_C2_S1_01','L_patch_1'),('dev_F1_S1_01','L_point_1')]:
        root=Path('work')/t
        x=geometry(t);z=unpack(root/'forces.npz')
        free=x['free'];pos=list(z['keys']).index
        # Read only 01.2 force arrays for the originally authorized development points.
        path=OUT.parent/'01'/prior[t][0]['file']
        assert sha(path)==prior[t][0]['sha256']
        with np.load(path,allow_pickle=False) as p:
            assert np.array_equal(free,p['free_dof'])
            points=p['Ffree_N']
        full=np.vstack((z['reference'][:,free],z['F'][[pos(k) for k in C]][:,free],points))
        b=z['F'][pos(key),free]
        ratio,basis,coeff=_exact_residual(_gram(full.T,b))
        item=index(read(OUT/root/'projection.csv'),'space','key')['contact',key]
        assert int(item['raw_rank'])==len(basis) and abs(sqrt(float(ratio))-float(item['eta_raw']))<1e-14
        rows.append(dict(tag=t,key=key,eta=item['eta'],eta_raw=item['eta_raw'],raw_rank=len(basis),
                     exact_ge_030=int(ratio>=Fraction(9,100)),eta_squared_exact=str(ratio),status='pass'))
        print(t,key,item['eta_raw'],flush=True)
    table('contact_tests.csv',rows)
if __name__=='__main__':run()

