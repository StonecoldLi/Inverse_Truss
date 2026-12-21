"""Healthy SI fixtures. All fields in a single node/element order per configuration."""
import numpy as np
from numpy.linalg import norm
from pilot_models import truss_geometry

KEYS = ('V', 'Q', 'C')
TARGET = {'P3': 2, 'P5': 3, 'T3': 21}
COEF = np.array([[1., 0.], [0., 1.], [1., .6]])


def need(ok, why):
    if not ok:
        raise ValueError(why)


def plane(tag):
    if tag == 'P3':
        p = [(0,0,0), (4,0,0), (2,0,2)]
        links = [(0,1), (0,2), (1,2)]
        roles = ['lower_chord', 'inclined', 'inclined']
        loaded = [2]
    else:
        p = [(0,0,0), (4,0,0), (4,0,2), (0,0,2), (2,0,1)]
        links = [(0,1), (1,2), (2,3), (3,0)] + [(i,4) for i in range(4)]
        roles = ['lower_chord','web','upper_chord','web'] + ['web']*4
        loaded = [3,2]
    mask = np.zeros((len(p),3), bool)
    mask[:,1] = True
    mask[0,:] = mask[1,2] = True
    forces = np.zeros((2,len(p),3))
    forces[0,loaded,2] = -2000./len(loaded)
    forces[1,loaded[0],0] = 800.
    return dict(xyz_m=np.array(p,float), connectivity=np.array(links), fixed_xyz=mask,
                node_ids=np.arange(1,len(p)+1), member_ids=np.arange(1,len(links)+1),
                area_m2=np.array([.0012 if 'chord' in r else .00075 for r in roles]),
                member_role=np.array(roles), E_Pa=np.full(len(links),210e9), parts_N=forces)


def box():
    m, _, _ = truss_geometry('T3', 0, np.random.default_rng(5101), bays=3)
    ids = list(m.nodes)
    ix = {k:i for i,k in enumerate(ids)}
    mask = np.zeros((len(ids),3),bool)
    for r in m.restraints:
        need(r.quantity == 'translation' and r.axis in [(1,0,0),(0,1,0),(0,0,1)], r)
        mask[ix[r.node],np.argmax(r.axis)] = True
    f = np.zeros((2,len(ids),3))
    cases = {q.id:q.actions for q in m.loads}
    for i,key in enumerate(('vertical','side')):
        for a in cases[key]:
            need(not any(a.moment), a)
            f[i,ix[a.node]] += a.force
    bars = m.elements
    need(len(ids)==16 and len(bars)==44 and all(b.kind=='axial_bar' for b in bars), 'T3')
    return dict(xyz_m=np.array(list(m.nodes.values())), node_ids=np.array(ids),
                connectivity=np.array([[ix[k] for k in b.nodes] for b in bars]),
                member_ids=np.array([b.member_id for b in bars]),
                member_role=np.array([m.member_roles[b.member_id] for b in bars]),
                area_m2=np.array([b.area for b in bars]), E_Pa=np.array([b.young for b in bars]),
                fixed_xyz=mask, parts_N=f)


def derive(x):
    p, links = x['xyz_m'], x['connectivity']
    d = p[links[:,1]] - p[links[:,0]]
    L = norm(d,axis=1)
    span = np.ptp(p,axis=0)
    mask = x['fixed_xyz']
    need(min(L)>0 and span.max()>0 and np.all(x['E_Pa']==210e9), 'material/length')
    for name in ('node_ids','member_ids','origin_node_ids','origin_member_ids'):
        need(len(set(x[name])) == len(x[name]), name)
    free, fixed = np.flatnonzero(~mask), np.flatnonzero(mask)
    F = COEF @ x['parts_N'].reshape(2,-1)
    need(np.linalg.matrix_rank(F[:2,free]) == 2 and norm(F[0,fixed])==300, 'part loads')
    x.update(free=free, fixed=fixed, end_ids=x['node_ids'][links], direction=d/L[:,None],
             length_m=L, EA_over_L_Npm=x['E_Pa']*x['area_m2']/L, span_m=span,
             Lref_m=span.max(), coefficients=COEF, F=F, keys=KEYS)
    return x


def configuration(raw, tag, enlarged, renamed):
    x = {k:v.copy() for k,v in raw.items()}
    x['parts_N'][0,0,2] -= 300.
    if enlarged:
        x['area_m2'][x['member_ids']==TARGET[tag]] *= 1.25
    if renamed:
        # New labels are disjoint. Reorder the rows too, then rebuild endpoints from IDs.
        n, m = len(x['node_ids']), len(x['member_ids'])
        a = np.roll(np.arange(n),1)
        b = np.arange(m)[::-1]
        links = x['node_ids'][x['connectivity'][b,::-1]]
        for k in ('node_ids','xyz_m','fixed_xyz'):
            x[k] = x[k][a]
        for k in ('member_ids','member_role','E_Pa','area_m2'):
            x[k] = x[k][b]
        x['parts_N'] = x['parts_N'][:,a]
        index = {v:i for i,v in enumerate(x['node_ids'])}
        x['connectivity'] = np.array([[index[i],index[j]] for i,j in links])
    for k,offset in [('node_ids',1000),('member_ids',2000)]:
        x['origin_'+k] = x[k].copy()
        if renamed:
            x[k] = offset + 7*np.arange(len(x[k]))
    return derive(x)


def alignment(x, y, tag, *, renamed=False, enlarged=False):
    """Reindex y by physical identity. Never match by response, position or support count."""
    def by_id(field):
        key = 'origin_'+field
        index = {k:i for i,k in enumerate(y[key])}
        need(set(index)==set(x[key]) and len(index)==len(y[key]),key)
        return np.array([index[k] for k in x[key]])
    a,b = by_id('node_ids'),by_id('member_ids')
    for k in ('xyz_m','fixed_xyz'):
        need(np.array_equal(x[k],y[k][a]),k)
    need(np.array_equal(x['parts_N'],y['parts_N'][:,a]),'parts_N')
    need(np.array_equal(x['coefficients'],y['coefficients']) and x['keys']==y['keys'],'load keys')
    dof = (3*a[:,None]+np.arange(3)).ravel()
    need(np.array_equal(x['F'],y['F'][:,dof]),'F')
    for k in ('E_Pa','member_role','length_m'):
        need(np.array_equal(x[k],y[k][b]),k)
    expected = x['area_m2'].copy()
    if enlarged:
        expected[x['origin_member_ids']==TARGET[tag]] *= 1.25
    need(np.array_equal(expected,y['area_m2'][b]),'area_m2')
    ends = x['origin_node_ids'][x['connectivity']]
    ends2 = y['origin_node_ids'][y['connectivity'][b]]
    need(np.array_equal(ends[:,::-1] if renamed else ends,ends2),'ends')
    need(np.array_equal(x['direction']*(-1 if renamed else 1),y['direction'][b]),'direction')
    return a,b


def fixtures():
    data = {}
    for tag in TARGET:
        raw = box() if tag=='T3' else plane(tag)
        group = data[tag] = {}
        for enlarged,state in enumerate(('base','area')):
            for rename,suffix in enumerate(('', '_rev')):
                x = group[state+suffix] = configuration(raw,tag,enlarged,rename)
                if rename:
                    alignment(group[state],x,tag,renamed=True)
                if enlarged:
                    alignment(group['base'+suffix],x,tag,enlarged=True)
        orig = group['base']
        expected = {100:'XYZ',112:'YZ',101:'Z'} if tag=='T3' else {
            k:('XYZ' if k==1 else 'YZ' if k==2 else 'Y') for k in orig['node_ids']}
        for node,mask in zip(orig['node_ids'],orig['fixed_xyz']):
            need(''.join(np.array(list('XYZ'))[mask]) == expected.get(node,''), (tag,node))
        need(np.count_nonzero(orig['EA_over_L_Npm']!=group['area']['EA_over_L_Npm'])==1, tag)
    return data
