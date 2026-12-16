"""Matched B0/B1 training, separate V validation process and frozen snapshot scoring."""
import copy
import csv
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from .. import pilot as ctl
from ..p2_schema.gate_guard import fingerprint
from . import metrics, model
from .metrics import require

ARMS = ("B0","B1")
EPOCHS = 100


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=.001, betas=(.9,.999), eps=1e-8,
                             weight_decay=0., foreach=False, fused=False)


def digest(obj):
    """Stable across devices, storage aliases, serialization filenames and process IDs."""
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            t=x.detach().cpu().contiguous()
            h.update(f"T{tuple(t.shape)}-{t.dtype}:".encode())
            h.update(t.numpy().tobytes())
        elif isinstance(x,np.ndarray):
            h.update(f"A{x.shape}-{x.dtype}:".encode())
            h.update(x.tobytes())
        elif isinstance(x,dict):
            h.update(b"{")
            for k in sorted(x,key=repr):
                visit(k)
                visit(x[k])
            h.update(b"}")
        elif isinstance(x,(tuple,list)):
            h.update(b"(" if isinstance(x,tuple) else b"[")
            for e in x:
                visit(e)
            h.update(b")")
        else:
            h.update((repr(x)+";").encode())
    visit(obj)
    return h.hexdigest().upper()


def snapshot_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state())


def restore_rng(rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["gpu"])


def _pack_rng():
    rng=snapshot_rng()
    engine,keys,*tail=rng["numpy"]
    return rng|{"numpy":(engine,keys.tolist(),*tail)}


def load_training_rng(path):
    rng=torch.load(path,map_location="cpu",weights_only=True)
    engine,keys,*tail=rng["numpy"]
    rng["numpy"]=(engine,np.array(keys,dtype=np.uint32),*tail)
    restore_rng(rng)


def tensor_targets(x):
    return {q:torch.as_tensor(x[q],device="cuda",dtype=torch.float32) for q in metrics.CHANNELS}


def finite(net,loss):
    grads = [p.grad for p in net.parameters() if p.requires_grad]
    require(all(g is not None for g in grads),"gradient_disconnected")
    values=torch.cat([loss.reshape(1)]+[g.flatten() for g in grads])
    require(torch.isfinite(values).all().item(),"train_loss_or_grad_nonfinite")


def _write_torch(path,obj):
    ctl.check_path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:
        torch.save(obj,f)


def _weights_path(root,arm,epoch):
    return root/"weights"/arm/f"epoch{epoch:03d}.pt"


def load_snapshot(root,arm,epoch,selection):
    file=_weights_path(root,arm,epoch)
    require(fingerprint(file)["sha256"]==selection[arm]["sha256"][str(epoch)],"snapshot_digest")
    net=model.Net()
    net.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
    require(digest(net.state_dict())==selection[arm]["model_sha256"][str(epoch)],"snapshot_parameters")
    return net.cuda().eval()


def _rows_file(root,role,arm,epoch):
    return root/"epochs"/role/arm/f"{epoch:03d}.csv"


def _read_table(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def log_access(root,ds,role):
    ctl.table(root/"access"/(role+".csv"),ds.log)


def _tagged(pair, role, arm, epoch, stage):
    fields = ("parent","seat_id","healthy","damaged","scale","member_id","member_role")
    return dict(arm=arm,epoch=epoch,step=12*epoch,role=role,stage=stage,**{k:pair[k] for k in fields})


@torch.no_grad()
def evaluate(root,ds,role,pairs,net,arm,epoch,stage="curve",cache=None):
    """Predict each of the four distinct parent states once, before opening its targets."""
    rows,active=[],[]
    try:
        return _evaluate(ds,role,pairs,net,arm,epoch,stage,cache,rows,active)
    except Exception:
        # No cross-role denominator table in this process. The controller joins the
        # roster on failure, marks untouched pairs missing and keeps validation locked.
        failed=[_tagged(p,role,arm,epoch,stage)|dict(status="failed") for p in active]
        path=Path(root)/f"prediction_failure_{role}_{arm}_{stage}_{epoch}.json"
        ctl.dumped(path,dict(role=role,arm=arm,stage=stage,epoch=epoch,reason=traceback.format_exc(),
                             rows=rows+failed,planned=len(pairs)))
        raise


def _evaluate(ds,role,pairs,net,arm,epoch,stage,cache,rows,active):
    net.eval()
    if cache is None:
        cache={}
    groups={}
    for p in pairs:
        require(p["role"]==role,"role_crossing")
        groups.setdefault(p["parent"],[]).append(p)
    for parent, roster in groups.items():
        active[:]=roster
        health,={r["healthy"] for r in roster}
        tags=[health]+[r["damaged"] for r in roster]
        require(len(tags)==len(set(tags))==4,"shared_healthy_states")
        for tag in tags:
            if tag not in cache:
                cache[tag]=model.prepare(ds.inputs(tag))
        gs=[cache[t] for t in tags]
        output=net(model.batch(gs))
        predictions={t:{} for t in tags}
        for q,dim in (("u","nf"),("N","m")):
            values=output[q].detach().cpu().numpy()
            offset=0
            for tag,g in zip(tags,gs,strict=True):
                predictions[tag][q]=values[offset:offset+g[dim]]
                offset+=g[dim]
            require(offset==len(values),"state_output_partition")
        # Validation and diagnostic targets are deliberately absent from the graph cache.
        ds.predicted(tags)
        y={tag:ds.targets(tag) for tag in tags}
        free=gs[0]["free"].cpu().numpy()
        for p in roster:
            active[:]=[p]
            other=p["damaged"]
            taginfo=_tagged(p,role,arm,epoch,stage)
            row=metrics.measure(predictions[health],predictions[other],y[health],y[other])
            for sub in ("h_","d_",""):
                j=int(free[row[sub+"u_worst_index"]])
                row[sub+"u_worst_id"]=f"{j//3+1}.{'XYZ'[j%3]}"
                row[sub+"N_worst_id"]=row[sub+"N_worst_index"]+1
            rows.append(taginfo|row)
            active.clear()
    summary=metrics.score_summary(rows,pairs)
    metrics.selectable(summary)
    return rows,summary


def _encode(net):
    data=io.BytesIO()
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},data)
    return data.getvalue()


def _read_exact(stream,size):
    blob=stream.read(size)
    require(len(blob)==size,"validation_pipe_closed")
    return blob


def _vworker(root,seed):
    """Child address space only, spawned with V capability and without T."""
    from .dataset import Dataset
    root=Path(root)
    require({k for k in os.environ if k.startswith("SALLOW_")}=={"SALLOW_V"},"V_only")
    model.deterministic(seed)
    ds=Dataset(root,"V")
    require(len(ds.pairs)==18,"validation_pairs")
    net=model.Net().cuda().eval()
    cache={}
    channels=sys.stdin.buffer
    curve={a:{} for a in ARMS}
    path_hashes={a:{} for a in ARMS}
    param_hashes={a:{} for a in ARMS}
    print("READY",flush=True)
    try:
        for epoch in range(1,EPOCHS+1):
            for arm in ARMS:
                index,size=struct.unpack("!II",_read_exact(channels,8))
                require(index==2*(epoch-1)+ARMS.index(arm) and 0<size<16*1024**2,"validation_sequence")
                blob=_read_exact(channels,size)
                state=torch.load(io.BytesIO(blob),map_location="cpu",weights_only=True)
                net.load_state_dict(state)
                sha=digest(state)
                del state
                start=time.perf_counter()
                rows,summary=evaluate(root,ds,"V",ds.pairs,net,arm,epoch,cache=cache)
                score=metrics.selectable(summary)
                retain=epoch in (2,100) or not curve[arm] or score<min(curve[arm].values())
                if retain:
                    path=_weights_path(root,arm,epoch)
                    ctl.write(path,blob)
                    path_hashes[arm][str(epoch)]=fingerprint(path)["sha256"]
                    param_hashes[arm][str(epoch)]=sha
                curve[arm][epoch]=score
                vfile=_rows_file(root,"V",arm,epoch)
                ctl.table(vfile,rows)
                torch.cuda.synchronize()
                ctl.dumped(vfile.with_suffix(".json"),summary|dict(arm=arm,epoch=epoch,
                     sha256=sha,seconds=time.perf_counter()-start,retained=retain))
                print("SCORED",flush=True)
        # No winner is locked before the two complete 100-round V curves exist.
        selected={}
        for arm in ARMS:
            best=metrics.choose(curve[arm])
            selected[arm]=dict(best=best,last=100,second=2,best_val=curve[arm][best],
                   updates=1200,epochs=100,sha256=path_hashes[arm],model_sha256=param_hashes[arm],
                   second_val=curve[arm][2],last_val=curve[arm][100],n_val=18,parents=6)
        ctl.dumped(root/"selection.json",selected)
        print("LOCKED",flush=True)
    finally:
        log_access(root,ds,"validation")


def _validation_child(root,seed,vpin):
    env={k:v for k,v in os.environ.items() if not k.startswith("SALLOW_")}
    env["SALLOW_V"]=vpin
    env.pop("PYTHONUTF8",None)
    command=[sys.executable,"-B","-c",
             "import sys; from Phase_2.src.p2_sanity.development import _vworker; _vworker(sys.argv[1],int(sys.argv[2]))",
             str(root),str(seed)]
    ctl.dumped(root/"validator_command.json",dict(command=command,capability="V",seed=seed))
    with (root/"validation.log").open("xb") as log:
        return subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                   stderr=log,env=env,cwd=ctl.ROOT,creationflags=subprocess.CREATE_NO_WINDOW)


def _ack(proc,name):
    response=proc.stdout.readline()
    require(response.strip()==name.encode(),"validator_"+name+"_failed_see_validation.log")


def _update(nets,opts,inputs,targets,split):
    losses={}
    for arm in ARMS:
        net=nets[arm].train()
        opts[arm].zero_grad(set_to_none=True)
        pieces=3 if split else 1
        sums=[]
        for k in range(pieces):
            subset=slice(k,k+1) if split else slice(None)
            out=model.predict_pairs(net,inputs[subset])
            term=metrics.loss(out,targets[subset],arm)
            (term/pieces).backward()
            sums.append(term.detach())
        loss=sum(sums)/pieces
        finite(net,loss)
        losses[arm]=float(loss)
    for arm in ARMS:
        opts[arm].step()
        require(torch.isfinite(torch.cat([p.detach().flatten() for p in nets[arm].parameters()])).all().item(),
                "parameter_nonfinite")
    return losses


def _checkpoint(nets,opts,epoch,step):
    return dict(epoch=epoch,step=step,rng=snapshot_rng(),arms={a:dict(
         model=copy.deepcopy(nets[a].state_dict()),optimizer=copy.deepcopy(opts[a].state_dict())) for a in ARMS})


def _matched_step(root,nets,opts,inputs,targets,epoch,step,micro):
    if micro:
        return _update(nets,opts,inputs,targets,True),True
    before=_checkpoint(nets,opts,epoch,step-1)
    try:
        return _update(nets,opts,inputs,targets,False),False
    except torch.cuda.OutOfMemoryError:
        # Both arms recover the same completed update, even if one has already stepped.
        ctl.write(root/"oom.log",traceback.format_exc())
        _write_torch(root/"weights"/"matched_recovery.pt",before)
        ctl.dumped(root/"microbatch.json",dict(from_step=step,microbatch=1,accumulate=3,factor=1/3,
                     arms=ARMS,recovery="weights/matched_recovery.pt",failed_attempts=1))
    for a in ARMS:
        opts[a].zero_grad(set_to_none=True)
        nets[a].load_state_dict(before["arms"][a]["model"])
        opts[a].load_state_dict(before["arms"][a]["optimizer"])
    restore_rng(before["rng"])
    del before
    gc.collect()
    torch.cuda.empty_cache()
    return _update(nets,opts,inputs,targets,True),True


def _load_batches(root,seed):
    data=ctl.read_json(root/"batches.json")
    batches=data["batches"]
    require(data["seed"]==seed and len(batches)==EPOCHS,"training_batch_seed")
    for row in batches:
        indices=[i for batch in row for i in batch]
        require(len(row)==12 and all(len(batch)==3 for batch in row)
                and all(type(i) is int for i in indices) and sorted(indices)==list(range(36)),
                "batch_not_permutation")
    return batches,fingerprint(root/"batches.json")["sha256"]


def _initialize(root,seed,batch_sha):
    nets,opts,initial={},{},{}
    for a in ARMS:
        model.deterministic(seed)
        net=model.Net().cuda()
        opt=optimizer(net)
        initial[a]=dict(seed=seed,parameters=sum(p.numel() for p in net.parameters()),
                        model=digest(net.state_dict()),optimizer=digest(opt.state_dict()),
                        batches=batch_sha,rng=digest(snapshot_rng()),normalization="analytic_per_graph")
        nets[a],opts[a]=net,opt
    require(initial["B0"]==initial["B1"],"unmatched_initialization")
    ctl.dumped(root/"initialization.json",initial)
    _write_torch(root/"weights"/"initial.pt",dict(model=nets["B0"].state_dict(),
                   optimizer=opts["B0"].state_dict(),seed=seed))
    return nets,opts,initial


def _save_checkpoint(root,net,opt,arm):
    path=root/"weights"/arm/"final_optimizer.pt"
    _write_torch(path,opt.state_dict())
    return dict(model=digest(net.state_dict()),optimizer=digest(opt.state_dict()),
                optimizer_file=fingerprint(path)["sha256"],rng=digest(snapshot_rng()),
                normalization=digest(dict(rule="analytic_per_graph",reference="nominal_EA")))


def run(run,seed,tick):
    from .dataset import Dataset
    root=Path(run)
    vpin=os.environ.pop("SALLOW_V")
    require({k for k in os.environ if k.startswith("SALLOW_")}=={"SALLOW_T"},"train_T_only")
    batches,batch_sha=_load_batches(root,seed)
    nets,opts,initial=_initialize(root,seed,batch_sha)
    ds=Dataset(root,"T")
    roster=ds.pairs
    require(len(roster)==36 and all(r["role"]=="T" for r in roster),"training_pair_count")
    child=_validation_child(root,seed,vpin)
    del vpin
    done=0
    micro=False
    try:
        _ack(child,"READY")
        cache,truth={},{}
        for pair in roster:
            for tag in (pair["healthy"],pair["damaged"]):
                if tag not in cache:
                    cache[tag]=model.prepare(ds.inputs(tag))
                    truth[tag]=tensor_targets(ds.targets(tag))
        require(len(cache)==48,"T_unique_states")
        def paired(items,pair):
            return items[pair["healthy"]],items[pair["damaged"]]
        inputs=[paired(cache,r) for r in roster]
        targets=[paired(truth,r) for r in roster]
        for h,d in inputs:
            require(torch.equal(h["su"],d["su"]) and torch.equal(h["sN"],d["sN"]),"paired_scale")
        for epoch,row in enumerate(batches,1):
            start=time.perf_counter()
            history=[]
            for batch in row:
                losses,micro=_matched_step(root,nets,opts,[inputs[i] for i in batch],[targets[i] for i in batch],
                                           epoch,done+1,micro)
                done+=1
                history.append(dict(step=done,pairs=batch,microbatch=1 if micro else 3,**losses))
            torch.cuda.synchronize()
            train_s=time.perf_counter()-start
            ctl.table(root/"epochs"/"updates"/f"{epoch:03d}.csv",history)
            for arm in ARMS:
                # Freeze and export exactly one model to the V process. No V value returns here.
                net=nets[arm].eval()
                start=time.perf_counter()
                blob=_encode(net)
                digest_model=digest(net.state_dict())
                pairs,summary=evaluate(root,ds,"T",roster,net,arm,epoch,cache=cache)
                tfile=_rows_file(root,"T",arm,epoch)
                ctl.table(tfile,pairs)
                ctl.dumped(tfile.with_suffix(".json"),summary|dict(arm=arm,epoch=epoch,
                          sha256=digest_model,train_both_s=train_s,seconds=time.perf_counter()-start,
                          step=done,loss=np.mean([b[arm] for b in history]).item(),
                          microbatch=1 if micro else 3))
                child.stdin.write(struct.pack("!II",2*(epoch-1)+ARMS.index(arm),len(blob)))
                child.stdin.write(blob)
                child.stdin.flush()
                _ack(child,"SCORED")
            tick(f"epoch_{epoch:03d}_of_100_updates_{done}")
        _ack(child,"LOCKED")
        child.stdin.close()
        require(child.wait(timeout=60)==0 and done==1200,"V_worker_or_update_count")
        final={a:_save_checkpoint(root,nets[a],opts[a],a) for a in ARMS}
        _write_torch(root/"weights"/"final_rng.pt",_pack_rng())
        for a in ARMS:
            final[a]["rng_file"]=fingerprint(root/"weights"/"final_rng.pt")["sha256"]
        ctl.dumped(root/"final_state.json",final)
        require(fingerprint(root/"batches.json")["sha256"]==batch_sha,"batches_modified")
        return dict(updates_per_arm=done,updates=2*done,epochs_per_arm=EPOCHS,train_pairs=36,val_pairs=18,
                    common=initial["B0"],microbatch=1 if micro else 3,retries=int(micro),
                    selection_sha256=fingerprint(root/"selection.json")["sha256"])
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=20)
        log_access(root,ds,"train")


def _combine(root,selection):
    all_pairs=[]
    curves=[]
    rows={}
    for arm in ARMS:
        scores={}
        for epoch in range(1,EPOCHS+1):
            merged=dict(arm=arm,epoch=epoch,step=epoch*12)
            for role,n in (("T",36),("V",18)):
                path=_rows_file(root,role,arm,epoch)
                points=_read_table(path)
                record=ctl.read_json(path.with_suffix(".json"))
                require(len(points)==n==record["completed"] and record["arm"]==arm and
                        record["epoch"]==epoch and len({r["damaged"] for r in points})==n and
                        all(r["arm"]==arm and r["role"]==role and int(r["epoch"])==epoch
                            and r["status"]=="completed" for r in points),"epoch_roster")
                if role=="T":
                    merged.update(model_sha256=record["sha256"],loss=record["loss"],microbatch=record["microbatch"])
                else:
                    require(merged["model_sha256"]==record["sha256"],"validation_model_mismatch")
                    scores[epoch]=record["total_rel_L2"]
                    merged["val_total_rel_L2"]=scores[epoch]
                merged.update({role+"_"+k:v for k,v in record.items() if k not in ("arm","epoch","sha256")})
                all_pairs.extend(points)
                rows[arm,epoch,role]=record
            curves.append(merged)
        require(metrics.choose(scores)==selection[arm]["best"] and selection[arm]["updates"]==1200
                and selection[arm]["last"]==100 and selection[arm]["second"]==2,"selection_mismatch")
    require(len(curves)==200 and len(all_pairs)==10800,"training_report_size")
    ctl.table(root/"dev_curves.csv",curves)
    return all_pairs,rows


def score(run,seed,tick):
    from .dataset import Dataset
    root=Path(run)
    require({k for k in os.environ if k.startswith("SALLOW_")}=={"SALLOW_B","SALLOW_R"},"score_BR_only")
    model.deterministic(seed)
    selection=ctl.read_json(root/"selection.json")
    selection_sha=fingerprint(root/"selection.json")["sha256"]
    all_pairs,rows=_combine(root,selection)
    scores=[]
    snapshot_rows=[]
    for role,n in (("B",18),("R",36)):
        ds=Dataset(root,role)
        require(len(ds.pairs)==n and all(r["role"]==role for r in ds.pairs),"diagnostic_roster")
        try:
            cache={}
            for arm in ARMS:
                for which in ("second","best","last"):
                    epoch=selection[arm][which]
                    net=load_snapshot(root,arm,epoch,selection)
                    pairs,summary=evaluate(root,ds,role,ds.pairs,net,arm,epoch,stage=which,cache=cache)
                    summary.update(arm=arm,stage=which,epoch=epoch,role=role,
                                   model_sha256=selection[arm]["model_sha256"][str(epoch)])
                    all_pairs.extend(pairs)
                    scores.append(summary)
                    tick(f"score_{arm}_{role}_{which}_{epoch}")
                    del net
        finally:
            log_access(root,ds,"score_"+role)
    for role in ("T","V"):
        for arm in ARMS:
            for which in ("second","best","last"):
                epoch=selection[arm][which]
                item=rows[arm,epoch,role]
                snapshot_rows.append({k:item[k] for k in scores[0] if k in item}|
                    dict(arm=arm,stage=which,epoch=epoch,role=role,model_sha256=item["sha256"]))
    scores=snapshot_rows+scores
    require(len(scores)==24 and len(all_pairs)==11124 and
            fingerprint(root/"selection.json")["sha256"]==selection_sha,"diagnostic_count")
    ctl.table(root/"per_pair_metrics.csv",all_pairs)
    ctl.table(root/"snapshot_scores.csv",scores)
    torch.cuda.synchronize()
    return dict(curves=200,pairs=len(all_pairs),diagnostic_pairs=324,snapshots=len(scores),
        best={a:dict(epoch=selection[a]["best"],val=selection[a]["best_val"]) for a in ARMS},
        best_scores=[{k:r[k] for k in ("arm","role","epoch","completed","total_rel_L2",
            "u_strong","u_wins","N_strong","N_wins","joint_strong","joint_wins","joint_macro")}
            for r in scores if r["stage"]=="best"])
