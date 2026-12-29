from fit_basis import *
def check(net,tr,lib,tags,indices,stage):
    # Hold the whole batch fixed. Compare every component loss against the explicit FP64 QR path.
    with torch.no_grad():sq,_,H,X,z,info=loss(tr,net,indices,True)
    assert not info.abs().max().item()
    full=[];zero=[]
    for t in tags:
        x=lib.inputs(t);Y=vals(lib.targets(t))
        diag={};P=predict_basis('Learned',net,x,x['F'],diag)
        full.extend(np.stack([(norm(v-u,axis=1)/norm(u,axis=1))**2 for v,u in zip(P,Y)],axis=1))
        if stage=='init':
            Q=predict_basis('V4',None,x,x['F'])
            zero.append(max(relative(u,v) for u,v in zip(P,Q)))
        assert diag['rank']==54 and diag['projected_residual']<1e-8 and diag['moment_error']<1e-8
    err=float(abs(sq.detach().cpu().numpy()-np.asarray(full)[indices.cpu().numpy()]).max())
    assert err<1e-8 and max(zero,default=0)<1e-9
    net.zero_grad(set_to_none=True)
    v,st=loss(tr,net,indices);v.backward()
    out=[]
    for j,par in enumerate(net.parameters()):
        idx=int(abs(par.grad).argmax());ad=par.grad.flatten()[idx].item();old=par.flatten()[idx].item()
        if stage=='init' and not ad:continue
        with torch.no_grad():
            for step_size in (1e-4,1e-5):
                par.flatten()[idx]=old+step_size;hi=loss(tr,net,indices)[0].item()
                par.flatten()[idx]=old-step_size;lo=loss(tr,net,indices)[0].item()
                par.flatten()[idx]=old
                fd=(hi-lo)/(2*step_size)
                out.append(dict(stage=stage,parameter=j,offset=idx,h=step_size,autograd=ad,finite_difference=fd,
                    rel=abs(ad-fd)/max(1e-10,abs(ad)),absolute=abs(ad-fd),max_square_delta=err,max_zero_rel=max(zero,default=0.)))
    print('check',stage,max(a['absolute'] for a in out),err,max(a['rel'] for a in out),flush=True)
    return out
def main():
    lib=view('train');tags=['train_C1_S1_01','train_C2_S2_01','train_F1_S3_01']
    tr=bank(lib,tags,'cpu');net,opt=init(tr,3)
    ii=torch.as_tensor([0,3,10,25,39,48,55,76,90,99,110,134,137,142,146,149])
    rows=check(net,tr,lib,tags,ii,'init')
    for j in range(40):step(tr,net,opt,(ii+j)%150)
    rows+=check(net,tr,lib,tags,ii,'step40')
    table(BAS/'finite_difference.csv',rows)
    assert all(r['absolute']<2e-8 or r['rel']<1e-4 for r in rows if r['h']==1e-5)
    # GPU throughput only, throwaway weights. No development input.
    gp=bank(lib,tags,'cuda')
    model,opt=init(gp,3)
    order0=torch.as_tensor(np.random.default_rng(308).integers(0,150,(120,16)),device='cuda')
    torch.cuda.reset_peak_memory_stats()
    for j in range(20):step(gp,model,opt,order0[j])
    torch.cuda.synchronize();t=time.perf_counter();probes=[]
    for j in range(20,120):probes.append(step(gp,model,opt,order0[j]))
    torch.cuda.synchronize();dt=time.perf_counter()-t
    arr=torch.stack(probes).cpu().numpy()
    assert np.isfinite(arr).all() and not arr[:,5].any()
    r=dict(passed=True,seed=3,tags=tags,seconds_100=dt,projected_seed_s=dt*200,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
         loss_last=arr[-1,0],max_abs_gradient_error=max(a['absolute'] for a in rows if a['h']==1e-5),
         zero_error=max(a['max_zero_rel'] for a in rows),max_explicit_square_difference=max(a['max_square_delta'] for a in rows),
         net_sha=sha(ROOT/'physical.py'),coarse_sha=sha(ROOT/'coarse.py'),train_sha=sha(BAS/'fit_basis.py'))
    print(r);dump(BAS/'preflight.json',r)
if __name__=='__main__':main()
