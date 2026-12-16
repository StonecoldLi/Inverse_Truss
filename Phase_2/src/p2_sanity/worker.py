"""Short-lived CUDA stage, launched only with an active controller reservation."""
import os
import sys
import importlib
import json
import time
from .. import pilot as ctl
from ..p2_geometry.pilot_sampler import require,plain
from ..p2_schema.gate_guard import SANITY_TASK as TASK,fingerprint
from ..p2_schema.budget_guard import BudgetGuard

STAGES={"single":("single","run",["single"]),"development":("development","run",["T","V"]),
        "score":("development","score",["B","R"]),"gradients":("gradients","run",["audit"]),
        "regressions":("regressions","run",["audit"]),"profile":("profile","run",["profile"])}


def launch():
    ctl.bootstrap_environment()
    name,stage=sys.argv[1:]
    root=ctl.RUNS/TASK/ctl.new_id(name)
    ctl.check_path(root)
    module,action,roles=STAGES[stage]
    key=name+"-"+stage
    token=os.environ.pop("SANITY_TICKET")
    book=BudgetGuard(ctl.RUNS)
    book._load_events()
    require(set(book.pending())=={key} and any(r["kind"]=="sanity_worker" and r.get("run")==key and
            r.get("ticket")==token and r.get("pid")==os.getppid() for r in book.events),"stage_reservation")
    require({s[7:] for s in os.environ if s.upper().startswith("SALLOW_")}=={v.upper() for v in roles},
            "worker_permission")
    require(not (root/"stages"/(stage+".json")).exists(),"worker_reuse")
    seed=int(os.environ["SANITY_SEED"])
    import torch
    from .model import deterministic
    deterministic(seed)
    require(torch.cuda.device_count()==1 and torch.version.cuda=="12.1" and
            torch.are_deterministic_algorithms_enabled(),"gpu_configuration")
    info=dict(name=torch.cuda.get_device_name(),total_bytes=torch.cuda.get_device_properties(0).total_memory,
              cuda=torch.version.cuda,torch=str(torch.__version__),deterministic=True,tf32=False,amp=False,
              workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],seed=seed,roles=roles,pid=os.getpid())
    ctl.dumped(root/"device"/(stage+".json"),info)
    def tick(event):
        print(json.dumps(plain(event),ensure_ascii=True,allow_nan=False),flush=True)
    kernel=getattr(importlib.import_module("."+module,__package__),action)
    torch.cuda.synchronize()
    start=time.monotonic()
    try:
        stats=kernel(root,seed,tick)
    finally:
        torch.cuda.synchronize()
    require(isinstance(stats,dict),"stage_result")
    ctl.dumped(root/"stages"/(stage+".json"),plain(dict(stage=stage,seconds_sync=time.monotonic()-start,
                 stats=stats,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())))
    print("FINISH",stage,flush=True)


if __name__=="__main__":
    launch()
