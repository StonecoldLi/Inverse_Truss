"""Trusted registration and observation gateway. No target state or label reader."""
from physics import *
def trusted(g):
    need(hashfile('registry/'+g+'.npz')==obj('pin.json')[g],'registration')
    return reg(g)
def streams(g,n):
    return np.random.default_rng(np.random.SeedSequence([211251+G.index(g),n]))
def names(g):
    return [g+'_'+w for w in ('full','sparse','main_cal','main_eval','fixed_cal','fixed_eval')]
def spec(key,x):
    s=key.split('_')
    return ('none' if len(s)==2 else s[1],len(x['pick']) if s[1]=='full' else psize(x))
def seal(v):
    h=hashlib.sha256()
    for k in sorted(v):
        a=np.asarray(v[k]);h.update(str((k,a.dtype,a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()
def raw(x,n,noise,base,cur):
    return dict(nodes=x['node_ids'][x['pick'][:n]],loads=np.array(loads[:2]),axis=np.array('Z'),unit=np.array('mm'),sigma=scales(x,noise)[:2],
        baseline=base,current=cur,base_valid=np.ones_like(base,bool),current_valid=np.ones_like(cur,bool))
def paired(b,c,bm,cm):
    need(b.shape==c.shape==bm.shape==cm.shape and bm.dtype==cm.dtype==bool and bm.all() and cm.all(),'masks or baseline unavailable')
    need(b.dtype==c.dtype==np.float64 and np.isfinite(b).all() and np.isfinite(c).all(),'finite')
    return c-b
def accept(x,v,n,noise,pin):
    need(set(v)==set('nodes loads axis unit sigma baseline current base_valid current_valid'.split()),'fields')
    need(str(v['axis'])=='Z' and str(v['unit'])=='mm','units')
    need(n in (psize(x),len(x['pick'])) and np.array_equal(v['nodes'],x['node_ids'][x['pick'][:n]]),'layout')
    need(np.array_equal(v['loads'],loads[:2]),'load order')
    need(np.array_equal(v['sigma'],scales(x,noise)[:2]),'registered sigma')
    b=v['baseline'];need(b.ndim==3 and len(b) and b.shape[1:]==(n,2),'shape')
    delta=paired(b,v['current'],v['base_valid'],v['current_valid'])
    if noise=='none':need(np.max(abs(b-x['base'][:n,:2]))<1e-8,'nominal baseline')
    need(seal(v)==pin,'trusted batch binding')
    return (delta/(np.sqrt(2)*v['sigma'])).reshape(len(b),-1)
def receive(key,x):
    noise,n=spec(key,x)
    return accept(x,data('visible/'+key+'.npz'),n,noise,obj('visible/bindings.json')[key])
def accept_extra(x,key,req,v,pin):
    need(set(v)==set('ix action node load sigma baseline current base_valid current_valid'.split()),'extra fields')
    active=np.flatnonzero(req>=0)
    need(np.array_equal(active,v['ix']) and np.array_equal(v['action'],req[active]),'unsolicited')
    acts=actions(x);i=v['action'];need(i.dtype.kind=='i' and (i>=0).all() and (i<len(acts)).all(),'action')
    r,l=np.array([a[:2] for a in acts])[i].T
    need(np.array_equal(x['node_ids'][x['pick'][r]],v['node']) and np.array_equal(np.array(loads)[l],v['load']),'action match')
    sigma=scales(x,spec(key,x)[0])[l]
    need(np.array_equal(sigma,v['sigma']),'extra scale')
    delta=paired(v['baseline'],v['current'],v['base_valid'],v['current_valid'])
    need(delta.shape==active.shape and seal(v)==pin,'extra binding')
    return delta/(np.sqrt(2)*sigma)
def canonical(ref,y):
    # Restore registered coordinates and unordered endpoints before inference.
    def order(a,b):
        loc={tuple(v):i for i,v in enumerate(b)}
        need(len(loc)==len(a)==len(b) and all(tuple(v) in loc for v in a),'geometry')
        return np.array([loc[tuple(v)] for v in a])
    nodes=order(ref['xyz_m'],y['xyz_m']);inv=np.argsort(nodes)
    bars=order(np.sort(ref['connectivity'],axis=1),np.sort(inv[y['connectivity']],axis=1))
    for k in ['free','fixed']:
        ix=y[k];need(np.array_equal(np.sort(3*inv[ix//3]+ix%3),np.sort(ref[k])),'partition')
    need(np.array_equal(y['force'][:,nodes],ref['force']) and np.array_equal(y['pick'],nodes[ref['pick']]),'registered forces and layout')
    for k in ['length_m','area_m2','E_Pa','member_role','density_kg_m3']:
        need(np.array_equal(y[k][bars],ref[k]),k)
    for k in ['ball_mass_kg','other_mass_kg']:need(np.array_equal(y[k][nodes],ref[k]),k)
    for k in ['member_ids','node_ids']:need(len(set(y[k]))==len(ref[k]),k)
    return nodes,bars
