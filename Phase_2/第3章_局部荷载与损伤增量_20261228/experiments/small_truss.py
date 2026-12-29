"""G106 opposed-force example. All IDs external. No case chosen from locked data."""
from cases import save
from bridge import *
def run(out):
    g='G106';y=bridge(g)
    out.mkdir(parents=True,exist_ok=True)
    for a in ['G106_2','G106_request']:
        assert not (out/(a+'.json')).exists()
    e=save(out,'G106_2',y,y['keys'],y['keys'],np.eye(2),BR[g]['tag'],'Triangular cross-section truss with two background forces.')
    q=dict(units='m,N',observations=[[n,'Z'] for n in [21,19,24,20,18,22,17,27]],
        candidates=[1,7,5,11,18,20,36,22,91,86,112,97],background=['Gtop','Lat'],
        queries=[dict(name='G106_pair_23',mode='M',coeff=[0.,0.],points=[[39,0.,0.,500.],[3,0.,0.,-500.]],
            changes=[[7,0.21889934216609327],[97,0.06742972849630141],[5,0.01072797247917667],[91,0.1880949049378797]])])
    dump(out/'G106_request.json',q)
    print(e)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)

