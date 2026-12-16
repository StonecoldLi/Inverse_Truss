"""Frozen synchronous gradients. No updates, no validation or evaluation labels."""
from predict import *
from train import digest
from itertools import combinations

def cos(x,y):
    d=np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/d) if d>0 else 'not_evaluable'

def vectors(net,data,keys,paired,loss):
    net.zero_grad(set_to_none=True)
    g,y=train_batch(data,keys,paired)
    vals=errors(net(g),y,g,loss)
    vals.mean().backward()
    grad={name:p.grad.detach().cpu().double().numpy() for name,p in net.named_parameters()}
    shared=np.concatenate([v.ravel() for k,v in grad.items() if k.startswith(('node.','edge.','load.','blocks.'))])
    bypass=np.concatenate([grad[k][j:].ravel() for k,j in [('disp.weight',3),('reaction.weight',3)]]
                         +[grad['force_head.weight'][1]])
    return shared,dict(loss=float(vals.mean()),local_N_head_norm=np.linalg.norm(grad['force_head.weight'][2]),
                local_embed_norm=np.linalg.norm(grad['local.weight']),bypass_head_norm=np.linalg.norm(bypass),
                stiffness_col_norm=np.linalg.norm(grad['edge.0.weight'][:,-1]))

def main():
    data=load('T')
    z=tensors(data,device='cpu')
    rows=[]
    for arm in read("selection.json")['arms']:
        cfg=read(RUNS/arm/'result.json')
        mode=cfg["mode"]
        paired=mode=='damage'
        batches=read(mode+'_order.json')[0]
        mixed=next(b for b in batches if len({data[t]["family"] for t,i in b})==3)
        for epoch in sorted(set([0,2,cfg["epochs"]]+([cfg["best"]] if paired else []))):
            if epoch==0:
                net,_=make(cfg['flags'],device="cpu")
                need(digest(net)==cfg['init_sha'],'init')
            else:
                net,_=restore(arm,epoch,'cpu')
            for batch_name,batch_keys in [('balanced',mixed),('all_T',[v for b in batches for v in b])]:
                params={}
                for family in ('F1','C1','C2'):
                    keys=[(t,k) for t,k in batch_keys if data[t]['family']==family]
                    v,fields=vectors(net,z,keys,paired,cfg["loss"])
                    params[family]=(v,fields,keys)
                norms={k:float(np.linalg.norm(v[0])) for k,v in params.items()}
                for family,(v,fields,keys) in params.items():
                    row=dict(arm=arm,mode=mode,epoch=epoch,step=epoch*len(batches),batch=batch_name,family=family,
                        keys=json.dumps(keys),n=len(keys),shared_norm=norms[family],
                        norm_ratio=max(norms.values())/min(norms.values()),**fields)
                    for other,(v2,_,_) in params.items():
                        row['cos_'+other]=cos(v,v2)
                    rows.append(row)
    table('grad_balance.csv',rows)
    print('T gradient groups',len(rows))

if __name__=='__main__': main()
