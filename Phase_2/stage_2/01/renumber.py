"""Node and member permutation check on physical inputs. No evaluation labels."""
from predict import *

def reorder(g,p,r):
    x=dict(g)
    inv=np.argsort(p)
    x['connectivity']=inv[g['connectivity'][r]]
    for k in ('xyz_m','supports'):
        x[k]=g[k][p]
    for k in ('E_Pa','area_m2','member_role','nu','density_kg_m3','outer_diameter_m','wall_m'):
        x[k]=g[k][r]
    x['F']=g['F'][:,p]
    x['members']=np.argsort(r)[g['members']].tolist()
    return x

def predict(net,x,g):
    d=torch.zeros(g["bars"],dtype=torch.float64)
    d[g["members"][0]]=.25
    u,n,r=net(single(x,torch.from_numpy(g['F'][32]),d))
    merged=np.empty_like(g['xyz_m'])
    merged[~g['supports']]=u.numpy()
    merged[g['supports']]=r.numpy()
    return merged,n.numpy()

@torch.no_grad()
def run(arm=None):
    deterministic(CFG['seed'])
    net=Operator(coarse=True,bypass=True,stiffness=True) if not arm else restore(arm,read('selection.json')['locked'][arm],'cpu')[0]
    net=net.double().eval()
    rng=np.random.default_rng(CFG['seed'])
    rows=[]
    for role in 'TVBR':
        for t,g in load(role,False).items():
            p=rng.permutation(g['nodes'])
            r=np.random.default_rng(19).permutation(g['bars'])
            g2=reorder(g,p,r)
            a,b=[features(z,'cpu',torch.float64) for z in (g,g2)]
            before,n=predict(net,a,g)
            after,m=predict(net,b,g2)
            nd=int((a['cell'][p]!=b['cell']).sum())
            mask=g2['supports']
            err=[relative(x,y,q)['rel'] for x,y,q in
                 [(after[~mask],before[p][~mask],'u'),(m,n[r],'N'),(after[mask],before[p][mask],'R')]]
            rows.append(dict(tag=t,model=arm or 'init',cell_change=nd,u=err[0],N=err[1],R=err[2],
                       passed=nd==0 and max(err)<1.e-10))
    print('relabel',arm,sum(r['passed'] for r in rows),max(max(r[q] for q in Q) for r in rows),flush=True)
    return rows

if __name__=='__main__':
    rows=run()
    table('renumber.csv',rows)
    need(all(r['passed'] for r in rows),'permutation')
