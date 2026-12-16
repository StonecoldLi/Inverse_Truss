"""Bind all predictions to a unique ordered input and checkpoint before attaching references."""
from network import *
from load_paths import SplitSupport
from types import SimpleNamespace

def group(data,mode,path='direct'):
    if mode=='damage':
        return [(t,32,k) for t in data for k in range(4)]
    return [(t,k,0) for t in data for k in (range(8,32) if path=='direct' else range(8))]

def inputs(z,keys):
    return pack([(z[t]['x'],z[t]['F'][k],z[t]['d'][d]) for t,k,d in keys])

def split(out,keys,data):
    ans={}
    for q,v in zip(Q,out):
        a=v.detach().cpu().numpy()
        sizes=[data[t][q].shape[1] for t,k,d in keys]
        need(sum(sizes)==len(a) and np.isfinite(a).all(),'invalid_output:'+q)
        for (t,k,d),r in zip(keys,np.split(a,np.cumsum(sizes)[:-1])):
            ans.setdefault(t+'_'+q,[]).append(r)
    return {k:np.stack(v) for k,v in ans.items()}

def identity(data):
    pairs=[]
    refs={}
    for t,g in data.items():
        for j,tag in enumerate(g['tags']):
            refs[tag]={q:g[q][32+j] for q in Q}
            if j:
                pairs.append(dict(healthy=t,damaged=tag,member_id=g['ids'][j-1],
                           member_role=('upper_chord','lower_chord','web')[j-1],
                           parent=g['parent'],role=g['role'],scale=g['scale'],seat_id=g['seat']))
    return SimpleNamespace(pairs=pairs,tags=list(refs),targets=refs.__getitem__)

def provenance(data,keys,epoch,step):
    result=[]
    for t,k,d in keys:
        tag=data[t]['tags'][d]
        load='C06' if k==32 else (BASIS[k] if k<8 else f'C{k-7:02d}')
        result.append(dict(tag=tag,case=load,member_id=data[t]['ids'][d-1] if d else None,
                           epoch=epoch,step=step,parent=data[t]['parent']))
    return result

def pair_score(data,out,records,epoch,step):
    pred={}
    for (t,_,d),meta in zip(group(data,'damage'),records,strict=True):
        tag=data[t]['tags'][d]
        need(meta['parent']==data[t]['parent'] and tag not in pred,"prediction_parent")
        pred[tag]=meta | {q:out[t+'_'+q][d] for q in Q}
    return score_c06(identity(data),pred,expected_epoch=epoch,expected_step=step)

def health_score(data,out):
    scores=[]
    for t,g in data.items():
        mat=[]
        for j,q in enumerate(Q):
            y=g[q][8:32]
            z=out[t+'_'+q]
            need(z.shape==y.shape and np.isfinite(z).all(),'validation_shape')
            mat.append(np.linalg.norm(z-y,axis=1)/np.maximum(np.linalg.norm(y,axis=1),CFG['floors'][j]))
        scores.append(np.mean(mat))
    return float(np.mean(scores))

def arm_dir(arm):
    return (ROOT/'review' if arm=='free_range' else RUNS)/arm

def response_model(arm,operator):
    return SplitSupport(operator) if arm=='free_range' else operator

def restore(arm,epoch,device=DVC):
    folder=arm_dir(arm)/f'e{epoch:03d}'
    meta=read(folder/'meta.json')
    path=folder/'weights.pt'
    need(meta['epoch']==epoch and meta['arm']==arm and sha(path)==meta['weight_sha'],'snapshot')
    net=Operator(**meta['flags'])
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    if arm=='free_range':
        need(meta['split_sha']==sha(ROOT/'load_paths.py'),'split_path')
    return response_model(arm,net).eval().to(device),meta
