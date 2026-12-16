"""One pre-registered pair. All measurements are after optimizer.step()."""
import time
import torch
import numpy as np
from .. import pilot as ctl
from ..p2_schema.gate_guard import fingerprint
from . import metrics,model
from .dataset import Dataset,anchor_pair


def run(run,seed,tick):
    t=time.monotonic()
    data=Dataset(run,"single")
    pair,=data.pairs
    tags=pair["healthy"],pair["damaged"]
    anchor_pair(pair)
    x=[data.inputs(k) for k in tags]
    y=[data.targets(k) for k in tags]
    assert np.array_equal(x[0]["actual_force_N"],x[1]["actual_force_N"])
    ctl.table(run/"access/single.csv",data.log)
    graphs=[tuple(model.prepare(a) for a in x)]
    targets=[tuple({q:torch.as_tensor(v,device="cuda",dtype=torch.float32) for q,v in z.items()} for z in y)]
    model.deterministic(seed)
    net=model.Net().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8,weight_decay=0)
    weights=run/"weights/single"
    weights.mkdir(parents=True,exist_ok=False)
    history=[]
    prefix=dict(pair=pair,seed=seed,parameters=sum(p.numel() for p in net.parameters()),architecture=str(net),
                device=torch.cuda.get_device_name(),dtype="float32",objective="B1",check_every=20,
                scales={k:float(graphs[0][0][k].item()) for k in ("su","sN")})
    def save(n):
        path=weights/f"step_{n}.pt"
        with path.open("xb") as f:
            torch.save(dict(step=n,model=net.state_dict(),optimizer=opt.state_dict(),
                            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state()),f)
        return fingerprint(path)["sha256"]
    prefix["initial_checkpoint"]=save(0)
    ctl.dumped(run/"single_setup.json",prefix)
    first=None
    passed=False
    for step in range(1,2001):
        net.train()
        opt.zero_grad(set_to_none=True)
        pred=model.predict_pairs(net,graphs)
        loss=metrics.loss(pred,targets,"B1")
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is None for p in net.parameters()) or not torch.isfinite(
                torch.cat([p.grad.reshape(-1) for p in net.parameters()])).all():
            raise ValueError("nonfinite_forward_backward_"+str(step))
        opt.step()
        if step%20:
            continue
        net.eval()
        with torch.no_grad():
            ph,pd=model.predict_pairs(net,graphs)[0]
            row=metrics.measure(ph,pd,*y)
        row.update(step=step,finite=True,loss_before_update=float(loss.detach()),elapsed_s=time.monotonic()-t)
        row["eligible"]=metrics.qualifies(row)
        history.append(row)
        passed=metrics.single_gate(history)
        if row["eligible"] or step==2000:
            row["checkpoint_sha256"]=save(step)
            with (weights/f"step_{step}.npz").open("xb") as f:
                np.savez_compressed(f,**{s+"_"+q:p[q].detach().cpu().numpy()
                    for s,p in (("h",ph),("d",pd)) for q in ("u","N")})
        ctl.dumped(run/f"single_checks/step_{step:04d}.json",row)
        if step%100==0 or step==20 or row["eligible"]:
            tick(dict(step=step,total_max=max(row[k+"_rel"] for k in ("h_u","h_N","d_u","d_N")),
                      du=row["u_delta_rel"],dN=row["N_delta_rel"],ok=row["eligible"]))
        if passed:
            break
    torch.cuda.synchronize()
    total_keys=("h_u_rel","d_u_rel","h_N_rel","d_N_rel")
    summary=dict(passed=passed,steps=step,checks=len(history),eligible=sum(r["eligible"] for r in history),
                 last=row,best_max_total=min(max(r[k] for k in total_keys) for r in history),
                 parameters=prefix["parameters"],elapsed_s=time.monotonic()-t)
    ctl.dumped(run/"single_graph_metrics.json",summary|dict(history=history,setup=prefix))
    ctl.table(run/"single_graph_checks.csv",history)
    if not passed:
        diag=dict(fixed_load_equal=True,free=len(y[0]["u"]),members=len(y[0]["N"]),
            damage_nonzero=np.flatnonzero(x[1]["continuous_damage"]).tolist(),d=x[1]["continuous_damage"].sum().item(),
            scales=prefix["scales"],feature_shapes={k:list(v.shape) for k,v in x[0].items()},
            tag_pair=tags,loss="L0 + Ldelta (0.01)",local_layers=4,mean_pool_every_layer=True,
            min_errors={k:min(r[k] for r in history) for k in (*total_keys,"u_delta_rel","N_delta_rel")},
            reason="No two consecutive eligible checks. No downstream training.")
        ctl.dumped(run/"single_diagnosis.json",diag)
    return summary
