"""Five isolated, synchronized copies of the final B1 checkpoint, after selection."""
import copy
import gc
import os
from pathlib import Path
import time

import numpy as np
import torch

from .. import pilot as ctl
from ..p2_schema.gate_guard import fingerprint
from . import development as dev, model, metrics
from .dataset import Dataset
from .metrics import require

MIB=1024**2
PHASES=("graph_s","transfer_s","forward_s","backward_s","update_s","total_s")


def _stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def _identity(net,opt):
    return dict(model=dev.digest(net.state_dict()),optimizer=dev.digest(opt.state_dict()),
                rng=dev.digest(dev.snapshot_rng()),
                normalization=dev.digest(dict(rule="analytic_per_graph", reference="nominal_EA")))


def _move(batch):
    return [{k:v.to("cuda") if torch.is_tensor(v) else v for k,v in g.items()} for g in batch]


def _step(net,opt,x,y):
    t0=_stamp()
    graph=[model.prepare(a,device="cpu") for a in x]
    values=[{q:torch.as_tensor(a[q],dtype=torch.float32) for q in metrics.CHANNELS} for a in y]
    t1=_stamp()
    gh,gd=_move(graph)
    yh,yd=_move(values)
    t2=_stamp()
    opt.zero_grad(set_to_none=True)
    pred=model.predict_pairs(net,[(gh,gd)])
    loss=metrics.loss(pred,[(yh,yd)],"B1")
    t3=_stamp()
    loss.backward()
    dev.finite(net,loss)
    t4=_stamp()
    opt.step()
    t5=_stamp()
    return dict(graph_s=t1-t0,transfer_s=t2-t1,forward_s=t3-t2,
                 backward_s=t4-t3,update_s=t5-t4,total_s=t5-t0,loss=float(loss.detach()))


def _scale(root,ds,master,master_opt,pair,progress):
    scale=pair["scale"]
    item=int(pair["seat_id"].split("_")[-1])
    key=(40,8,item,1)
    stream=np.random.SeedSequence(20261213,spawn_key=key)
    profile_seed=int(stream.generate_state(1)[0])
    rng=np.random.Generator(np.random.PCG64(stream))
    progress.update(seat_id=pair["seat_id"],scale=scale,member_id=pair["member_id"],
                    warmup=0,measured=0,validation_pairs=0,spawn_key=key,seed=profile_seed,
                    generator="PCG64",initial_sha256=dev.digest(rng.bit_generator.state))
    tags=[pair["healthy"],pair["damaged"]]
    x=[ds.inputs(t) for t in tags]
    y=[ds.targets(t) for t in tags]
    before=_identity(master,master_opt)
    original_rng=dev.snapshot_rng()
    log=[]
    try:
        model.deterministic(profile_seed)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        net=copy.deepcopy(master).train()
        opt=dev.optimizer(net)
        require(dev.digest(net.state_dict())==before["model"] and not opt.state,"independent_copy")
        for i in range(5):
            log.append(dict(step=i+1,phase="warmup",**_step(net,opt,x,y)))
            progress["warmup"]+=1
        start=_stamp()
        for i in range(100):
            log.append(dict(step=i+6,phase="measured",**_step(net,opt,x,y)))
            progress["measured"]+=1
        end=_stamp()
        alloc=torch.cuda.max_memory_allocated()/MIB
        reserved=torch.cuda.max_memory_reserved()/MIB
        validation_start=_stamp()
        points,score=dev.evaluate(root,ds,"V",ds.val_pairs,net,"B1",100,stage="profile_"+scale)
        validation_s=_stamp()-validation_start
        require(len(points)==score["completed"]==18,"profile_validation_count")
        # These are copy-only updates, not additional steps on the selected B1 model.
        for p in points:
            p["source_step"]=p.pop("step")
            p["copy_updates"]=105
        ctl.table(root/"profile"/(scale+"_validation.csv"),points)
        measured=log[5:]
        progress.update(validation_pairs=len(points),validation_s=validation_s,
                        val_total_rel_L2=score["total_rel_L2"],wall_s=end-start,
                        step_sum_s={k:sum(r[k] for r in measured) for k in PHASES},
                        step_mean_s={k:sum(r[k] for r in measured)/len(measured) for k in PHASES},
                        peak_training_allocated_MiB=alloc,peak_training_reserved_MiB=reserved,
                        peak_allocated_MiB=torch.cuda.max_memory_allocated()/MIB,
                        peak_reserved_MiB=torch.cuda.max_memory_reserved()/MIB,
                        nodes=len(x[0]["xyz_m"]),members=len(x[0]["connectivity"]),
                        copy_rng_after_sha256=dev.digest(dev.snapshot_rng()))
        del net,opt
    finally:
        dev.restore_rng(original_rng)
        after=_identity(master,master_opt)
        progress.update(master_before=before,master_after=after,unchanged=before==after)
        if log:
            ctl.table(root/"profile"/(scale+"_steps.csv"),log)
        require(before==after,"profile_modified_master")
    require(progress["measured"]==100 and progress["warmup"]==5 and
            all(np.isfinite(r[k]) and r[k]>=0 for r in log for k in PHASES),"profile_steps")
    return progress


def run(run,seed,tick):
    root=Path(run)
    require({k.upper() for k in os.environ if k.upper().startswith("SALLOW_")}=={"SALLOW_PROFILE"},
            "profile_only")
    model.deterministic(seed)
    ds=Dataset(root,"profile")
    require([p["scale"] for p in ds.profile_pairs]==["S1","S2","S3","S4","S5"] and
            all(p["member_role"]=="upper_chord" for p in ds.profile_pairs) and
            len(ds.val_pairs)==18,"profile_plan")
    selection=ctl.read_json(root/"selection.json")
    require(selection["B1"]["last"]==100 and selection["B1"]["updates"]==1200,
            "unfinished_B1")
    master=dev.load_snapshot(root,"B1",100,selection)
    opt=dev.optimizer(master)
    prior=ctl.read_json(root/"final_state.json")["B1"]
    path=root/"weights"/"B1"/"final_optimizer.pt"
    rngfile=root/"weights"/"final_rng.pt"
    require(fingerprint(path)["sha256"]==prior["optimizer_file"] and
            fingerprint(rngfile)["sha256"]==prior["rng_file"],"profile_master_files")
    opt.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    dev.load_training_rng(rngfile)
    frozen=_identity(master,opt)
    require(all(prior[k]==v for k,v in frozen.items()),"profile_master_initial")
    report=dict(arm="B1",epoch=100,main_updates=1200,batch_pairs=1,
                timing="Synchronized wall times. Graph construction on CPU, explicit transfer to CUDA. "
                       "Forward includes zero_grad and loss. Backward includes gradient finiteness. "
                       "Data loading is outside measured steps. Full V included in combined memory peaks.",
                digest_before=frozen,scales=[],passed=False)
    try:
        for p in ds.profile_pairs:
            progress={}
            report["scales"].append(progress)
            _scale(root,ds,master,opt,p,progress)
            ctl.dumped(root/"profile"/(p["scale"]+".json"),progress)
            tick("profile_"+p["scale"]+"_5_100_V18")
        report["passed"]=True
    finally:
        report["digest_after"]=_identity(master,opt)
        report["unchanged"]=report["digest_before"]==report["digest_after"]
        report["passed"]=report["passed"] and report["unchanged"]
        ctl.dumped(root/"gpu_cost_profile.json",report)
        dev.log_access(root,ds,"profile")
    require(report["passed"],"profile_final")
    scales=report["scales"]
    return dict(scales=len(scales),updates=sum(x["measured"]+x["warmup"] for x in scales),
         measured=sum(x["measured"] for x in scales),validation_pairs=sum(x["validation_pairs"] for x in scales),
         peak_allocated_MiB=max(x["peak_allocated_MiB"] for x in scales),
         peak_reserved_MiB=max(x["peak_reserved_MiB"] for x in scales),unchanged=report["unchanged"])
