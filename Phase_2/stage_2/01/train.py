"""Fixed paired experiments. Model fitting reads only T. V is used in no_grad evaluation."""
from predict import *
from probe import sync, sequence
import time, copy, traceback

def flags_for(name,base=None):
    if name in CFG['health_grid']:
        loss,route=name.split('_')
        return 'health',loss,dict(linear=route=='linear')
    if name in ('range','free_range'):
        _,loss,f=flags_for(base)
        return 'health',loss,dict(f,coarse=True)
    if name in CFG['damage_grid']:
        _,_,f=flags_for(base['local'])
        return 'damage','pair',dict(f,coarse=base['coarse'],bypass=name[1]=='1',stiffness=name[4]=='1')
    raise ValueError(name)

def digest(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()

def snapshot(net,epoch,step,score,rows,out):
    return dict(state=copy.deepcopy(net.state_dict()),epoch=epoch,step=step,score=score,rows=rows,out=out)

def fit(name,tr,va,val,base=None):
    folder=arm_dir(name)
    mode,loss,flags=flags_for(name,base)
    pair=mode=='damage'
    orderfile=mode+'_order.json'
    order=read(orderfile)
    config=dict(arm=name,mode=mode,flags=flags,loss=loss,order_sha=sha(ROOT/orderfile),
            config_sha=sha(ROOT/'config.json'),index_sha=sha(ROOT/'index.json'),net_sha=sha(ROOT/'network.py'))
    if name=='free_range':
        config.update(split_sha=sha(ROOT/'load_paths.py'),support='free force input, R=internal-Fc')
    if (folder/'result.json').exists():
        prev=read(folder/'result.json')
        if name in CFG['health_grid'] and prev["net_sha"]!=config["net_sha"]:
            # Only cell assignment changed. Replay the local V predictions before reuse.
            need(not prev['flags'].get('coarse') and
                 prev['net_sha']==sha(ROOT/'superseded_center/network.py'),'local_provenance')
            with torch.no_grad():
                x=inputs(va,group(val,'health'))
                for e in sorted({2,prev['best'],prev['epochs']}):
                    model,meta=restore(name,e)
                    z=split(model(x),group(val,'health'),val)
                    saved=archive(folder/f'e{e:03d}'/'V.npz')
                    need(all(np.array_equal(z[k],saved[k]) for k in z),'changed_local_prediction:'+name)
            print('reused after exact V replay',name,flush=True)
            config['net_sha']=prev['net_sha']
        need(all(prev[k]==v for k,v in config.items()),'changed_experiment:'+name)
        return prev
    net,opt=make(flags)
    model=response_model(name,net)
    init=digest(net)
    keys=group(val,mode)
    gv=inputs(va,keys)
    cfg=CFG[mode]
    need(sum(len(ep) for ep in order)==1200,'step_count')
    need(order==json.loads(json.dumps(sequence(mode))),'batch_order')
    summary=config|dict(init_sha=init,params=sum(p.numel() for p in net.parameters()),
                        epochs=cfg['epochs'],batch=cfg['batch'])
    print('start',name,init[:10],summary['params'],flush=True)
    folder.mkdir(parents=True,exist_ok=True)
    start=sync()
    torch.cuda.reset_peak_memory_stats()
    step=0
    curve=[]
    kept={}
    best=None
    for epoch,blocks in enumerate(order,1):
        model.train()
        s=sync()
        obj=[]
        for keys_train in blocks:
            g,y=train_batch(tr,keys_train,pair)
            obj.append(train_step(model,opt,g,y,loss))
            step+=1
        training_s=sync()-s
        losses=torch.stack(obj).cpu().numpy()
        need(np.isfinite(losses).all(),f'loss_nonfinite:{name}:{epoch}')
        s=sync()
        model.eval()
        with torch.no_grad():
            records=provenance(val,keys,epoch,step)
            out=split(model(gv),keys,val)
            if pair:
                res=pair_score(val,out,records,epoch,step)
                need(res['completed']==18,'V_incomplete')
                score=res['total_rel_L2']
            else:
                score=health_score(val,out)
            need(np.isfinite(score),'score_nonfinite')
            validation_s=sync()-s
            save_best=best is None or score<best['score']
            if save_best or epoch in (2,cfg['epochs']):
                snap=snapshot(net,epoch,step,score,records,out)
                if save_best: best=snap
                if epoch in (2,cfg['epochs']): kept[epoch]=snap
        row=dict(arm=name,epoch=epoch,step=step,train_objective=float(losses.mean()),V=score,
                 train_s=training_s,validation_s=validation_s)
        curve.append(row)
        if epoch%10==0 or epoch==2:
            table(folder/'curve.csv',curve)
            print(name,epoch,step,'loss %.6g V %.6g best %.6g seconds %.2f'%(
                  losses.mean(),score,best['score'],time.perf_counter()-start),flush=True)
    kept[best['epoch']]=best
    for epoch,snap in kept.items():
        d=folder/f"e{epoch:03d}"
        d.mkdir(exist_ok=True)
        torch.save(snap['state'],d/'weights.pt')
        np.savez(d/'V.npz',**snap['out'])
        save(d/'meta.json',summary|{k:snap[k] for k in ('epoch','step','score','rows')}|
            dict(weight_sha=sha(d/'weights.pt'),pred_sha=sha(d/'V.npz')))
    result=summary|dict(best=best['epoch'],val=best['score'],last=score,second=curve[1]['V'],step=step,
        train_s=sum(r['train_s'] for r in curve),validation_s=sum(r['validation_s'] for r in curve),
        peak_MiB=torch.cuda.max_memory_allocated()/2**20,wall_s=sync()-start)
    save(folder/'result.json',result)
    return result

def main():
    need(read('contract.json')['checks']==864 and len(csvrows('resource_probe.csv'))==9,'missing preflight')
    renumber=csvrows('renumber.csv')
    need(len(renumber)==36 and all(r['passed']=='True' for r in renumber),'permutation preflight')
    deterministic(CFG['seed'])
    val=load('V')
    tr,va=tensors(load('T')),tensors(val)
    healthy=[fit(name,tr,va,val) for name in CFG['health_grid']]
    loc=min(healthy,key=lambda x:x['val'])
    longer=fit('range',tr,va,val,loc['arm'])
    choice=dict(local=loc['arm'],coarse=longer['val']<loc['val'])
    save('healthy_choice.json',choice)
    damage=[fit(name,tr,va,val,choice) for name in CFG['damage_grid']]
    results=healthy+[longer]+damage
    need(len({r['init_sha'] for r in results})==1,'initialization')
    for mode in ['health','damage']:
        need(len({r['order_sha'] for r in results if r['mode']==mode})==1,'batchorder')
    need(sum(x['step'] for x in results)==10800,'planned updates')
    table('training.csv',[{k:v for k,v in r.items() if k!='flags'}|r['flags'] for r in results])
    choice.update(healthy='range' if choice['coarse'] else choice['local'],
                  paired=min(damage,key=lambda x:x['val'])['arm'],arms=[r['arm'] for r in results],
                  locked={r['arm']:r['best'] for r in results})
    save('selection.json',choice)
    print(choice,flush=True)

if __name__=='__main__':
    try: main()
    except Exception:
        with (ROOT/'interruptions.log').open('a',encoding='utf8') as f: traceback.print_exc(file=f)
        raise
