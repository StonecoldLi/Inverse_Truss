"""Only the 24 designated development parents. No label or model imports."""
import numpy as np
from numpy.linalg import norm
import networkx as nx
from pilot_models import truss_geometry
from view02 import View
from Phase_2.src.p2_schema import io_adapters

PATTERNS = ('fixed','alternating')


def roster(read):
    source = {r['seat_id']:r for r in read('00/split_plan.csv') if r['kind']=='parent'}
    train = {r[a+'_parent'] for r in read('04/scale_split.csv') for a in 'SM'}
    assert len(train)==182 and len(source)==200
    plan = []
    picks = {('S1',0):'C1',('S1',1):'F1',('S3',0):'C2',('S3',1):'C1'}
    for row in read('04/dev_grid.csv'):
        band = row['scale']
        if band not in ('S1','S3'):
            continue
        tag, form = row['tag'],row['family']
        v = int(tag[-1])-1
        rec = source[tag]
        assert rec['parent']==row['parent'] and rec['parent'] not in train
        assert rec['role']=='select18' and all(row[k]==rec[k] for k in ('family','scale','m','n'))
        plan.append(dict(family='G1',band=band,pattern=PATTERNS[v],parent=row['parent'],
                         base=tag,form=form,m=int(row['m']),n=int(row['n']),seed='',
                         pick=int(picks[band,v]==form)))
    for band,start in [('short',4),('long',8)]:
        for v,pat in enumerate(PATTERNS):
            for n in range(start,start+3):
                seed = 52000+10*n+v
                tag = f'box{n:02d}_{v}'
                plan.append(dict(family='T',band=band,pattern=pat,parent=f'dev52:{tag}:{seed}',
                                 base=tag,form='box',m='',n=n,seed=seed,pick=int(n==start+1)))
    assert len({p['parent'] for p in plan})==len(plan)==24
    return plan


def finish(x):
    nodes,edges = x['xyz_m'],x['connectivity']
    assert np.unique(x['node_ids']).size==len(nodes) and np.unique(x['member_ids']).size==len(edges)
    d = nodes[edges[:,1]]-nodes[edges[:,0]]
    L = norm(d,axis=1)
    assert L.min()>0 and len(np.unique(np.sort(edges,axis=1),axis=0))==len(edges)
    x.update(fixed=np.flatnonzero(x['mask']), free=np.flatnonzero(~x['mask']),
             length_m=L,direction=d/L[:,None],end_ids=x['node_ids'][edges],
             Lref_m=np.ptp(nodes,axis=0).max())
    return x


def grid(p,view):
    # Bind geometry only to the admitted dev input and its corresponding ID table.
    t = p['base']
    x = view.inputs(t,['C01'])
    del x['F']
    x.update({k:v.astype(int) for k,v in view.ids(t).items()})
    m,n = p['m'],p['n']
    top = np.unique(x['connectivity'][x['member_role']=='upper_chord'])
    assert len(x['member_ids'])==8*m*n and len(top)==(m+1)*(n+1)
    a = top[np.lexsort((x['xyz_m'][top,1],x['xyz_m'][top,0]))].reshape(m+1,n+1)
    q = x['xyz_m'][a]
    assert np.allclose(q[:,:,0],q[:,0:1,0]) and np.allclose(q[:,:,1],q[0:1,:,1])
    assert np.all(np.diff(q[:,0,0])>0) and np.all(np.diff(q[0,:,1])>0)
    mask = np.zeros_like(x['xyz_m'],bool)
    if p['form']=='F1':
        mask[a[[0,0,m,m],[0,n,0,n]]] = True
    elif p['form']=='C1':
        mask[a[:,[0,n]],1:] = True
        mask[a[0,0],0] = True
    else:
        assert p['form']=='C2'
        mask[a[:,[0,n]],2] = mask[a[[0,m],:],2] = True
        mask[a[[0,0,m,m],[0,n,0,n]]] = True
    assert np.array_equal(np.flatnonzero(mask),x['fixed']) and np.array_equal(np.flatnonzero(~mask),x['free'])
    x.update(mask=mask,load_grid=a,density_kg_m3=np.full(8*m*n,7850.))
    L = x['length_m']
    finish(x)
    assert np.max(abs(x['length_m']-L))<1e-12
    def diagonals(v):
        return np.array([(a[i,j+1],a[i+1,j]) if v and (i+j)%2 else (a[i,j],a[i+1,j+1])
                         for i in range(m) for j in range(n)])
    v = PATTERNS.index(p['pattern'])
    y = dict(x,connectivity=np.vstack((x['connectivity'],diagonals(v))),
             member_ids=np.r_[x['member_ids'],x['member_ids'].max()+1+np.arange(m*n)])
    for field in ('member_role','area_m2','E_Pa','density_kg_m3'):
        vals = np.unique(x[field][x['member_role']=='upper_chord'])
        assert len(vals)==1
        y[field] = np.concatenate([x[field],np.repeat(vals,m*n)])
    return x,finish(y),np.vstack((x['connectivity'],diagonals(1-v)))


def box(p):
    n = p['n']
    def make(v):
        model,_,_ = truss_geometry(p['base'],v,np.random.default_rng(p['seed']),bays=n)
        nodes = list(model.nodes)
        ix = {node:i for i,node in enumerate(nodes)}
        mask = np.zeros((len(nodes),3),bool)
        for r in model.restraints:
            assert r.quantity=='translation' and r.axis in [(1,0,0),(0,1,0),(0,0,1)]
            mask[ix[r.node],np.argmax(r.axis)] = True
        assert set(zip(*np.where(mask)))=={(ix[100],d) for d in range(3)} | {
            (ix[100+4*n],1),(ix[100+4*n],2),(ix[101],2)}
        bars = model.elements
        assert len(bars)==13*n+5 and len(nodes)==4*(n+1) and all(e.kind=='axial_bar' for e in bars)
        return finish(dict(xyz_m=np.array(list(model.nodes.values())),node_ids=np.array(nodes),
                    connectivity=np.array([[ix[i] for i in e.nodes] for e in bars]),
                    member_ids=np.array([e.member_id for e in bars]),
                    member_role=np.array([model.member_roles[e.member_id] for e in bars]),
                    E_Pa=np.array([e.young for e in bars]),area_m2=np.array([e.area for e in bars]),
                    density_kg_m3=np.array([e.density for e in bars]),mask=mask,
                    load_grid=np.array([[ix[100+4*i+j] for j in (2,3)] for i in range(1,n)])))
    v = PATTERNS.index(p['pattern'])
    return make(1-v),make(v),None


def history(root):
    # Reconstruct only historical node coordinates from generator seeds.
    for v in (0,1):
        scenarios = [(20261121+20*v+i,3+v) for i in range(5)]
        for seed,count in [(20261122,11),(20261123,19)]:
            scenarios.extend(([seed,0,v,i],3+v) for i in range(count))
        for seed,sizes in [(20261124,(3,6,6)),(20261125,(3,6,6)),(202611281,(8,8))]:
            for c,size in enumerate(sizes):
                scenarios.extend(([seed,0,v,c,i],5 if c==len(sizes)-1 else 3+v) for i in range(size))
        for seed,n in scenarios:
            model,_,_ = truss_geometry('geometry',v,np.random.default_rng(seed),bays=n)
            yield str(seed),np.array(list(model.nodes.values()))
    for spec in io_adapters._INPUTS[4:]:
        item = io_adapters._adapt(root,spec)
        assert item.coordinate_quantum_m<=1e-4
        yield item.source_id,item.xyz_m


def distinct(tag,xyz,previous):
    # Same necessary bound as p2_schema/dedup._radius_reject with band 0.002 m.
    def radii(p): return np.sort(norm(p-p.mean(0),axis=1))
    r = radii(xyz)
    for other,p in previous:
        gap = ''
        if len(p)==len(xyz):
            b = radii(p)
            gap = abs(r-b).max()
            assert gap > .004+64*np.finfo(float).eps*max(1.,r[-1],b[-1]),(tag,other,gap)
        yield dict(base=tag,other=other,nodes=len(r),other_nodes=len(p),radius_gap_m=gap,
                   reason='node_count' if gap=='' else 'radius_bound')


def isomorphic(x,edges):
    # No ID, coordinate, role or A labels. Non-isomorphism is stronger than for full records.
    def graph(links):
        g = nx.Graph()
        f = x['F'][:5].reshape(5,-1,3)
        for i,bc in enumerate(x['mask']):
            g.add_node(i,bc=tuple(bc),forces=f[:,i].ravel())
        g.add_edges_from(links.tolist())
        return g
    def same(i,j):
        return i['bc']==j['bc'] and np.allclose(i['forces'],j['forces'],atol=1e-8,rtol=1e-12)
    return nx.is_isomorphic(graph(x['connectivity']),graph(edges),node_match=same)
