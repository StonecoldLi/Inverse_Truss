"""Sanity controller. Exclusive accounting, separate capability-scoped processes, no FE execution."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,json,os,sys,time,subprocess,traceback,uuid
import numpy as np
import psutil
from .. import pilot as ctl
from ..p2_schema.budget_guard import BudgetGuard,logical_bytes,encode
from ..p2_schema.gate_guard import (SPEC_DIGEST,SANITY_TASK as TASK,APPROVAL,VERSION,archive_bindings,
        authorization,GateError,fingerprint,LIMITS,path_record)
from ..p2_schema.acceptance import parse_junit
from ..p2_geometry.pilot_sampler import plain,read_table,require
from ..p2_geometry.pilot_revision import _thread_state
from ..p2_apdl import revision as previous
from ..p2_apdl.runner import _stop
from . import dataset,metrics
from .worker import STAGES

D,REV=dataset.D,dataset.REV
PRIOR=ctl.RUNS/"summary/20261215T122526_d8a72d2d"
CONFIG=ctl.ROOT/"Phase_2/configs/sanity_v1_2.json"
PIN="5759FCF240902B07DB147C20EDFF480529024413AB0B45955DBA63E0E513E685"
TEST="Phase_2/tests/test_p2_3_sanity.py"
DECISION=ctl.ROOT/"Phase_2/reviews/1.2/pi_approval_record_supplement_20261215_P2.2A.md"
MIB=1024**2
CAPS={"single":(560,220),"development":(2900,650),"score":(520,180),"gradients":(970,180),
      "regressions":(450,110),"profile":(820,160)}
COST_ORDER=list(STAGES)


def sha(p):
    return fingerprint(p)["sha256"]


def ref(p):
    return path_record(ctl.ROOT,p.relative_to(ctl.ROOT))


def sources():
    files=sorted((ctl.ROOT/"Phase_2/src").rglob("*.py"))+[ctl.ROOT/TEST]+sorted(
           p for p in CONFIG.parent.iterdir() if p.is_file())
    for path in files:
        ctl.check_path(path)
    return [ref(p) for p in files]


def records(obj):
    if isinstance(obj,dict):
        if set(("path","sha256","present","bytes"))<=obj.keys():
            yield {k:obj[k] for k in ("path","sha256","present","bytes")}
        else:
            for v in obj.values():
                yield from records(v)
    elif isinstance(obj,list):
        for v in obj:
            yield from records(v)


def evidence():
    require(sha(CONFIG)==PIN,"configuration_pin")
    cfg=ctl.read_json(CONFIG)
    require(sha(DECISION)==cfg["approval_D_sha256"] and sha(PRIOR/"evidence_index.csv")==cfg["index_sha256"],
            "approved_D_digest")
    doc=json.loads(DECISION.read_text(encoding="utf-8-sig").split("```json")[1].split("```")[0])
    require(doc["decision"]=="APPROVED" and doc["approved_summary_id"]==PRIOR.name and
            doc["approved_index_sha256"]==cfg["index_sha256"] and doc["work_order"]["sha256"]==SPEC_DIGEST
            and doc["authorization_history"]["revision_run_id"]==REV.name and
            doc["authorize_next_task"] is False and doc["pi"]=="LJF","prior_result_scope")
    originals={r["path"]:r for r in records(doc) if r["present"]}
    for name,r in originals.items():
        require(ref(ctl.ROOT/name)==r,"D_attachment_"+name)
    for p in (DECISION,CONFIG,D/"gate.json",REV/"gate.json",PRIOR/"manifest.json",PRIOR/"evidence_index.csv",
              REV/"dependencies.json",D/"dependencies.json",D/"random_streams.json",D/"damaged_pairs_manifest.csv",
              D/"regression_manifest.csv",D/"gradient_manifest.csv",D/"apdl_budget_ledger.csv"):
        r=ref(p)
        originals[r["path"]]=r
    for r in ctl.read_json(D/"dependencies.json")["originals"]:
        require(ref(ctl.ROOT/r["path"])==r,"prior_dependency_"+r["path"])
        originals[r["path"]]=r
    return list(originals.values())


def check_request(args,authority,run,out,src):
    require(not run.exists() and not out.exists() and run.name!=out.name and not args.direct_authorization and
            args.parent==REV.name,"E_request_or_parent")
    bind=archive_bindings(ctl.ROOT,args.approval,TASK)
    require(all(authority[k]==v for k,v in bind.items()),"E_work_order")
    valid=authorization(ctl.ROOT,args.approval,None,TASK)
    return validate_launch(authority,valid,launch_scope(run.name,out.name,args.retry_from))


def launch_scope(run_id,summary_id,retry_from):
    return dict(run_id=run_id,summary_id=summary_id,parent=REV.name,
                parent_sha256=sha(REV/"gate.json"),index_sha256=sha(PRIOR/"evidence_index.csv"),
                retry_from=retry_from,retry_gate_sha256=sha(ctl.RUNS/TASK/ctl.new_id(retry_from)/"gate.json")
                if retry_from else None)


def validate_launch(authority,valid,scope):
    require(authority==valid and valid.get("archive_passed") is True and
            valid.get("mode")=="record_validated" and valid.get("task")==TASK and
            valid.get("limits")==LIMITS,"E_approval")
    permits=valid.get("sanity_runs")
    require(isinstance(permits,list) and all(isinstance(r,dict) for r in permits),"E_scope_format")
    permit=[p for p in permits if p.get("run_id")==scope["run_id"]]
    require(len(permit)==1 and permit[0]==scope and scope["parent_sha256"] and scope["index_sha256"]
            and (not scope["retry_from"] or scope["retry_gate_sha256"]),"E_run_or_retry_scope")
    return hashlib.sha256(encode(scope)).hexdigest()


def plan_stream():
    ss=np.random.SeedSequence(20261213,spawn_key=(40,1,0,1))
    seed=int(ss.generate_state(1)[0])
    rng=np.random.Generator(np.random.PCG64(ss))
    state=rng.bit_generator.state
    batches=[rng.permutation(36).reshape(12,3).tolist() for _ in range(100)]
    require(all(sorted(sum(r,[]))==list(range(36)) for r in batches),"batch_permutation")
    return seed,state,batches


def streams(run):
    seed,state,batches=plan_stream()
    ctl.dumped(run/"random_streams.json",dict(entropy=20261213,key=[40,1,0,1],training_seed=seed,
         intentional_sharing=["single reset","initial weights B0/B1","epoch orders B0/B1"],
         algorithm="PCG64",initial=state,initial_sha256=hashlib.sha256(encode(state)).hexdigest()))
    ctl.dumped(run/"batches.json",dict(seed=seed,batches=batches))
    return seed


def failure(name,why,path,scope="E"):
    return dict(zip(ctl.FAILURE_COLUMNS,[TASK,name,"","work order 1.2 §5",str(why)[:1400],scope,
                    str(why)[:1400],"",path,""]))


def offline(run,seed,stats,book,t0,bound,failures):
    from .controls import cases
    registry=[entry for entry,obs in cases(seed)]
    from .record_recheck import require_registry
    require_registry(registry)
    os.environ.pop("SANITY_REVIEW",None)
    stats["tests_expected"]=len(registry)
    ctl.dumped(run/"registered_tests.json",registry)
    os.environ["SANITY_SEED"]=str(seed)
    cmd=[sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",TEST,"--basetemp",str(run/"pytest_tmp"),
         "--junitxml",str(run/"pytest.xml"),"-o","junit_family=xunit1"]
    ctl.dumped(run/"pytest_command.json",cmd)
    code,rss=ctl.monitor_test(cmd,run,book,t0,bound)
    rows=parse_junit(run/"pytest.xml",registry)
    ctl.table(run/"test_inventory.csv",rows)
    for row in rows:
        if row["status"]!="passed":
            failures.append(failure(row["case_id"],row["result"],f"{TASK}/{run.name}/"+row["log"],"offline"))
    stats.update(tests_pass=sum(r["status"]=="passed" for r in rows),pytest_peak_bytes=rss)
    require(code==0 and len(rows)==stats["tests_pass"]==len(registry),"offline_test_failure")
    return dict(passed=True,expected=len(rows),checks=len(rows),layers=dict(Counter(r["layer"] for r in rows)))


def stage_gpu(run,stage,book,seed,perm,limit,bound,start,req):
    key=run.name+"-"+stage
    ticket=uuid.uuid4().hex
    cmd=[sys.executable,"-B","-m","Phase_2.src.p2_sanity.worker",run.name,stage]
    caps=STAGES[stage][2]
    env={k:v for k,v in os.environ.items() if not k.startswith("SALLOW_") and k!="PYTHONUTF8"}
    env.update({"SALLOW_"+k:perm[k] for k in caps})
    env.update(SANITY_SEED=str(seed),SANITY_TICKET=ticket,CUBLAS_WORKSPACE_CONFIG=":4096:8",
               PYTHONIOENCODING="utf-8",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
    ctl.dumped(run/"commands"/(stage+".json"),dict(cmd=cmd,roles=caps,limit=limit,root=str(ctl.ROOT)))
    book.add("sanity_worker",run=key,ticket=ticket,pid=os.getpid(),approval_request=req)
    log=run/"logs"/(stage+".log")
    peak=0
    with log.open("xb") as handle:
        proc=subprocess.Popen(cmd,env=env,cwd=ctl.ROOT,stdout=handle,stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            current=psutil.Process(proc.pid)
            next_tick=time.monotonic()+15
            while proc.poll() is None:
                now=time.monotonic()
                if now-start>limit-12:
                    raise GateError("gpu_reservation_stop")
                size=logical_bytes(ctl.RUNS)
                book.peak=max(book.peak,size)
                require(size<=bound-6*MIB,"disk_segment_stop")
                try:
                    peak=max(peak,current.memory_info().rss+sum(p.memory_info().rss for p in current.children()))
                except psutil.NoSuchProcess:
                    pass
                if now>next_tick:
                    book.add("heartbeat",run=key,gpu_s=now-start,peak_rss=peak)
                    next_tick=now+20
                time.sleep(.6)
        except BaseException:
            _stop(proc)
            raise
    if proc.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0,log.stat().st_size-1350))
            tail=stream.read().decode("utf8","replace")
        raise GateError("worker_"+stage+" "+tail)
    value=ctl.read_json(run/"stages"/(stage+".json"))
    return value["stats"]|dict(peak_cpu_bytes=peak,seconds_sync=value["seconds_sync"],
                              allocated=value["allocated"],reserved=value["reserved"])


def update_access(run):
    records=[]
    for path in sorted((run/"access").glob("*.csv")):
        for r in read_table(path):
            require(r["allowed"]=="True" and "ood_eval" not in r["path"].lower(),"access_violation")
            records.append(dict(log=path.name,**r))
    ctl.table(run/"feature_access.csv",records, None if records else ["log","purpose","tag","kind","path","sha256","allowed"])
    return dict(Counter(r["purpose"] for r in records))


def validate_stage(name,stats):
    require(stats.get("passed",True) is True,"stage_failed_"+name)
    targets={"single":{"passed":True},"development":{"updates":2400,"updates_per_arm":1200},
             "score":{"curves":200,"pairs":11124,"snapshots":24},
             "gradients":{"directions":19},"regressions":{"states":6,"arms":2},
             "profile":{"scales":5,"updates":525,"measured":500}}
    require(all(stats[k]==v for k,v in targets[name].items()),"denominator_"+name)
    if name in ("gradients","regressions"):
        require(stats["rows"]==stats["expected"]>0,"incomplete_audit_"+name)


def restored_rows(run):
    s=ctl.read_json(run/"single_graph_metrics.json")
    rows=s["history"]
    require([r["step"] for r in rows]==list(range(20,s["steps"]+1,20)) and
            all(r["eligible"]==metrics.qualifies(r) for r in rows) and
            not any(metrics.single_gate(rows[:n]) for n in range(2,len(rows))) and
            metrics.single_gate(rows)==s["passed"],"single_stop")
    if s["passed"]:
        for r in rows[-2:]:
            require(sha(run/"weights/single"/f"step_{r['step']}.pt")==r["checkpoint_sha256"],"single_weights")
    return s["passed"]


def saved(run,c):
    require(c["tests_pass"]==c["tests_expected"]==len(read_table(run/"test_inventory.csv"))>0,
            "test_coverage")
    require(all(r["status"]=="passed" for r in parse_junit(run/"pytest.xml",ctl.read_json(run/"registered_tests.json"))),
            "test_results")
    require(restored_rows(run),"single_gate")
    for stage in STAGES:
        validate_stage(stage,c[stage])
    idx=ctl.read_json(run/"data_index.json")
    tags={p["damaged"] for k in ("T","V","B","R") for p in ctl.read_json(run/f"data_{k}.json")["pairs"]}
    anchor,=ctl.read_json(run/"data_single.json")["pairs"]
    require(idx["parents"]==36 and idx["pairs"]==108 and idx["states"]==144+int(anchor["damaged"] not in tags) and
            all(sha(run/("data_"+k+".json"))==v for k,v in idx["allow_sha256"].items()),"data_index")
    selection=ctl.read_json(run/"selection.json")
    curves=read_table(run/"dev_curves.csv")
    require(len(curves)==200 and {(r["arm"],int(r["epoch"])) for r in curves}==
            {(a,i) for a in ("B0","B1") for i in range(1,101)},"curve_count")
    for a in ("B0","B1"):
        scores={int(r["epoch"]):float(r["V_total_rel_L2"]) for r in curves if r["arm"]==a}
        p=selection[a]
        require(p["best"]==metrics.choose(scores) and p["best_val"]==scores[p["best"]] and
                p["second"]==2 and p["last"]==100 and p["updates"]==1200,"selection")
        for i in (2,p["best"],100):
            require(sha(run/"weights"/a/f"epoch{i:03d}.pt")==p["sha256"][str(i)],"weight_hash")
    expected={}
    for k in ("T","V","B","R"):
        expected[k]={r["damaged"] for r in ctl.read_json(run/("data_"+k+".json"))["pairs"]}
    seen=set()
    with (run/"per_pair_metrics.csv").open(encoding="utf-8-sig",newline="") as file:
        for r in csv.DictReader(file):
            role,a,epoch,which=r["role"],r["arm"],int(r["epoch"]),r["stage"]
            name=r["damaged"]
            require(a in selection and name in expected[role] and r["status"]=="completed" and
                    ((role in ("T","V") and which=="curve" and 1<=epoch<=100) or
                    (role in ("B","R") and which in ("second","best","last") and selection[a][which]==epoch)),
                    "pair_identity")
            k=(role,a,epoch,which,name)
            require(k not in seen,"pair_duplicate")
            seen.add(k)
    require(len(seen)==11124,"pair_count")
    require(len(read_table(run/"gradient_audit.csv"))==c["gradients"]["rows"] and
            len(read_table(run/"symmetry_regression.csv"))==c["regressions"]["rows"] and
            (run/"gpu_cost_profile.json").is_file(),"audits")
    require(all(r["allowed"]=="True" and "ood_eval" not in r["path"].lower() for r in read_table(run/"feature_access.csv")),
            "access_log")
    from . import pair_recheck,vector_recheck,record_recheck
    return {name:mod.verify(run,c) for name,mod in
            (("pairs",pair_recheck),("vectors",vector_recheck),("records",record_recheck))}


def check_capacity(spent):
    require(spent["cpu_s"]+150+420+300+240+180<=LIMITS["cpu_s"] and
            spent["gpu_s"]+1500<=LIMITS["gpu_s"],"full_request_budget")


def execute(args,authority,environment):
    run=ctl.RUNS/TASK/ctl.new_id(args.id)
    out=ctl.RUNS/"summary"/ctl.new_id(args.summary_id)
    for path in (run,out,ctl.RUNS/"_budget"):
        ctl.check_path(path)
    src=sources()
    req=check_request(args,authority,run,out,src)
    upstream=[]
    read_start=time.monotonic()
    # Verify both sealed D trees without starting tests or reservations.
    result=previous.verify(PRIOR)
    require(result["technical_status"]=="通过" and result["labels"]==625 and result["modes"]==72,
            "revision_verification")
    prior=PRIOR
    if args.retry_from:
        prior=run.parent/ctl.new_id(args.retry_from)
        require(verify(prior,prior_checked=True)["technical_status"]=="返工","retry_source")
    readonly_seconds=time.monotonic()-read_start
    with BudgetGuard(ctl.RUNS) as book:
        book.open()
        if req:
            require(not any(r.get("approval_request")==req for r in book.events),"used_request")
        require(not run.exists() and not out.exists(),"existing_folder")
        book.ensure_disk((60+96+48+sum(mb for _,mb in CAPS.values())+90+100+12)*MIB)
        check_capacity(book.spent())
        book.add("E_request",run=run.name,summary=out.name,parent=REV.name,approval_request=req,
                 source=sha(CONFIG),retry_from=args.retry_from)
        start=ctl.now()
        c=dict(steps={},stage="preflight",tests_pass=0,tests_expected=0,upstream=result,
               read_only_verification_s=readonly_seconds)
        failures=read_table(prior/"failures.csv")
        c["history"]=len(failures)
        status="返工"
        def segment(name,bill,seconds,mb,fn):
            c["stage"]=name
            key=run.name if not c["steps"] else run.name+"-"+name
            bound=logical_bytes(ctl.RUNS)+mb*MIB
            if bill=="gpu_s":
                keep=90*(len(STAGES)-COST_ORDER.index(name)-1)
                seconds=min(seconds,int(LIMITS["gpu_s"]-book.spent()["gpu_s"])-keep)
                require(seconds>75,"gpu_reserve")
            book.reserve(key,{bill:seconds},(mb+12)*MIB)
            t=book.start(key)
            print("START",name,flush=True)
            ok=False
            try:
                data=fn(t,bound,seconds)
                c[name]=plain(data)
                if bill=="gpu_s":
                    validate_stage(name,data)
                    if name=="single":
                        require(restored_rows(run),"single_replay")
                require(logical_bytes(ctl.RUNS)<bound,"segment_disk")
                require(sources()==src,"frozen_source_changed")
                ok=True
            finally:
                dt=time.monotonic()-t
                c["steps"][name]=dict(bill=bill,seconds=dt,passed=ok,event=key)
                book.settle(key,**{bill:dt})
                print("STEP",name,ok,round(dt,3),flush=True)

        def setup(t,bound,seconds):
            run.mkdir(parents=True,exist_ok=False)
            (run/"logs").mkdir()
            (run/"access").mkdir()
            ctl.dumped(run/"authority.json",authority)
            upstream.extend(evidence())
            if args.retry_from:
                upstream.extend(ref(prior/f) for f in ("gate.json","manifest.json","failures.csv","report.md"))
            ctl.dumped(run/"dependencies.json",upstream)
            ctl.dumped(run/"commands.json",dict(argv=sys.orig_argv,root=str(ctl.ROOT),args=vars(args),
                  controller="Phase_2.src.pilot.sanity_controller",workers="commands/*.json"))
            threads=_thread_state()
            require(threads["threads"]==1,"numeric_threads")
            ctl.dumped(run/"environment.json",ctl.environment_details(environment)|dict(numpy_openblas=threads,
                       device_workers="device/*.json",compute_device="CPU controller, CUDA workers",
                       gpu_compute="worker logs, if started",gpu_limits=CAPS))
            for r in src:
                p=run/"snapshot"/r["path"]
                ctl.write(p,(ctl.ROOT/r["path"]).read_bytes())
                require(sha(p)==r["sha256"],"snapshot_mismatch")
            seed=streams(run)
            c["seed"]=seed
            return dict(passed=True,source_files=len(src),references=len(upstream),seed=seed)
        try:
            segment("preflight","cpu_s",150,60,setup)
            seed=c["seed"]
            segment("offline","cpu_s",420,96,lambda t,b,s:offline(run,seed,c,book,t,b,failures))
            segment("data","cpu_s",300,48,lambda *a:dataset.freeze(run))
            for stage,(seconds,mb) in CAPS.items():
                segment(stage,"gpu_s",seconds,mb,lambda t,b,lim:stage_gpu(run,stage,book,seed,
                         c["data"]["allow_sha256"],lim,b,t,req))
            status="通过"
        except BaseException as error:
            c["exception"]=str(error)
            detail=traceback.format_exc()
            print(detail[-2300:],flush=True)
            ctl.write(run/"raw_exception.log",detail)
            failures.append(failure(c["stage"],str(error),f"{TASK}/{run.name}/raw_exception.log"))
        closekey=run.name+"-end"
        book.reserve(closekey,{"cpu_s":240},90*MIB)
        t=book.start(closekey)
        try:
            try:
                c["access"]=update_access(run)
                if status=="返工":
                    from .pair_recheck import failure_diagnostics
                    c["incomplete_scores"]=failure_diagnostics(run)
                if status=="通过":
                    c["rechecked"]=saved(run,c)
                    require(evidence()==upstream[:len(evidence())],"changed_dependencies")
                    status="受限通过" if limited(c) else "通过"
            except BaseException as error:
                status="返工"
                detail=traceback.format_exc()
                ctl.write(run/"closing_exception.log",detail)
                print(detail,flush=True)
                c["closing_exception"]=str(error)
                failures.append(failure("closing",str(error),f"{TASK}/{run.name}/closing_exception.log"))
            if (run/"oom.log").exists():
                failures.append(failure("batch","CUDA OOM, restored common optimizer step",f"{TASK}/{run.name}/oom.log"))
            c["failure_rows"]=len(failures)
            ctl.table(run/"failures.csv",failures,ctl.FAILURE_COLUMNS)
            ctl.dumped(run/"measurements.json",c)
            ctl.write(run/"report.md",report(run,out,status,c))
            ctl.write(run/"reproduce_verify.ps1",ctl.retrieval_script(run))
            common=dict(task=TASK,version=VERSION,run_id=run.name,summary_id=out.name,technical_status=status,
                        parent=REV.name,work_order_sha256=SPEC_DIGEST,authorize_next_task=False,
                        retry_from=args.retry_from,archive_passed=authority["archive_passed"])
            ctl.dumped(run/"manifest.json",common|dict(start=start,end=ctl.now(),authority=authority,
                counts=c,inputs=upstream,source=src,outputs=observed(run)))
            ctl.dumped(run/"gate.json",common|dict(sealed_sha256=observed(run)))
        finally:
            book.settle(closekey,cpu_s=time.monotonic()-t)
        close(run,out,book,common,upstream,c,authority)
        print("END",run.name,out.name,status.encode("unicode_escape"),sha(out/"evidence_index.csv"),flush=True)
        print(json.dumps(book.snapshot(),ensure_ascii=True),flush=True)
        return int(status=="返工")


def limited(c):
    # Report all scientific diagnostics separately from the implementation status.
    g=c["gradients"]
    rows=[r for r in c["score"]["best_scores"] if r["role"] in ("V","B")]
    return (not g.get("strong") or not g.get("effective") or not g.get("evaluable") or
            g.get("near_zero",0)>=g["evaluable"] or g["negative"]>0 or
            {(r["arm"],r["role"]) for r in rows}!={(a,k) for a in ("B0","B1") for k in ("V","B")} or
            any(not r["joint_strong"] or r["joint_wins"]<r["joint_strong"] for r in rows))


def report(run,out,status,c):
    p=f"../../{TASK}/{run.name}"
    root=f"../../summary/{out.name}"
    def seconds(name):
        return c["steps"].get(name,{}).get("seconds",0.)
    lines=["# P2.3-Sanity　开发集管线体检","",
      f"**{status}**　运行 {run.name}，仅执行工单 1.2 的 E。 [预算]({root}/budget.md) · [失败及历史诊断]({root}/failures.csv) · [证据索引]({root}/evidence_index.csv) · [机器结果]({p}/measurements.json)","",
      f"[事实] 前级使用 [D 修订汇总](../../summary/{PRIOR.name}/pilot_summary.md)，绑定 36 个父组、625 个直解、108 个原配对、19 个方向和 72 个模态键。旧包的 9 项原生 SMISC 叠加异常保留。未新增求解、换样、调阈值、扩库或触及盲测。","",
      "[事实] 执行依据见本次授权记录。技术检查与正式审查分列。","",
      "## 按执行顺序记录","",
      "|子步|范围及完成数|误差或检查结果|墙钟 s|证据|","|---|---|---|---:|---|"]
    def row(k,name,value,detail,path):
        lines.append(f"|{name}|{value}|{detail}|{seconds(k):.3f}|[查看]({p}/{path})|")
    ready=c["steps"].get("preflight",{}).get("passed") is True
    row("preflight","输入锁定","1/1 前级修订包" if ready else "0/1",
        "原索引及依赖已核回" if ready else "预检未完成",
        "dependencies.json" if ready else "raw_exception.log")
    if "tests_pass" in c and (run/"test_inventory.csv").is_file():
        row("offline","离线控制",f"{c['tests_pass']}/{c['tests_expected']}","逐项实测与预期原因","test_inventory.csv")
    if "data" in c:
        a=c["data"]
        row("data","标签与隔离",f"{a['states']} 态含锚点，108/108 核心对",f"{a['inputs_checked']} 个物理字段和 {a['target_channels']} 个目标通道逐值差 0，{a['controls']} 个注入检查","data_index.json")
    if "single" in c:
        a=c["single"]
        h=a["last"]
        row("single","单图",f"{a['steps']} 次更新，{a['eligible']}/{a['checks']} 个检查点合格",
            f"末次健/损 u {h['h_u_rel']:.4%}/{h['d_u_rel']:.4%}，N {h['h_N_rel']:.4%}/{h['d_N_rel']:.4%}，增量 u/N {h['u_delta_rel']:.4%}/{h['N_delta_rel']:.4%}",
            "single_graph_metrics.json")
    if "development" in c:
        a=c["development"]
        row("development","B0 与 B1",f"各 {a['updates_per_arm']}/1200 更新，每轮 36 T 和 18 V",
            "共同初始化及批序，独立 V 进程按全精度最小值选轮","selection.json")
    if "score" in c:
        a=c["score"]
        row("score","冻结评分",f"{a['pairs']}/11124 对次，24/24 组汇总","B、R 仅评锁定后快照","snapshot_scores.csv")
    if "gradients" in c:
        g=c["gradients"]
        row("gradients","三方梯度",f"{g['rows']}/{g['expected']} 项，{g['snapshots']} 个去重快照",
            f"细步最大 e，FE {g['max_fe_fine']:.4g}，网络自身 {g['max_ad_fine']:.4g}","gradient_audit.csv")
    if "regressions" in c:
        g=c["regressions"]
        row("regressions","六项回归",f"{g['rows']}/336 通道比较，{g['zero_backward']}/24 零载反传",
            f"重编号最大归一误差 FP32 {g['max_fp32_ratio']:.5g}（占上限 {g['max_fp32_ratio']/1e-5:.4%}），FP64 {g['max_fp64_ratio']:.5g}（占上限 {g['max_fp64_ratio']/1e-10:.6%}）。另有 288 项仅记录偏差","symmetry_regression.csv")
    if "profile" in c:
        g=c["profile"]
        row("profile","五档测速",f"{g['measured']}/500 实测，25 预热，90/90 V 对次",
            f"显存峰值 allocated/reserved {g['peak_allocated_MiB']:.1f}/{g['peak_reserved_MiB']:.1f} MiB","gpu_cost_profile.json")
    if status=="返工":
        err=c.get("closing_exception") or c.get("exception")
        lines+=["",f"[事实] 停于 {c['stage']}。{str(err)[-500:]}。未完成步骤不计为通过，详见失败表和运行日志。"]
        if (run/"single_diagnosis.json").exists():
            lines+=["","[事实] 单图未获得连续两次合格检查点。已保留全部检查点、实载配对、物理尺度、损失与感受野诊断。未开展多图训练。"]
    if "score" in c:
        lines+=["","## 两臂冻结最佳轮","",
               "每个父图的共享健康只算一次。总量列为父组等权相对误差，强通道和双强列为逐对胜数及其冻结分母。空集合不可评。","",
              "|臂|用途|轮|总量|位移强胜|轴力强胜|双强联合胜|联合父组均值|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in c["score"]["best_scores"]:
            def win(k):
                n=r[k+"_strong"]
                return str(r[k+"_wins"])+"/"+str(n) if n else "不可评"
            macro=r["joint_macro"]
            m="不可评" if isinstance(macro,str) else f"{macro:.2%}"
            lines.append(f"|{r['arm']}|{r['role']}|{r['epoch']}|{r['total_rel_L2']:.4%}|{win('u')}|{win('N')}|{win('joint')}|{m}|")
        lines+=["",f"[事实] 见[完整曲线]({p}/dev_curves.csv)、[逐对物理误差]({p}/per_pair_metrics.csv)和[访问记录]({p}/feature_access.csv)。R 组无位移强或双强对。弱通道均保留在训练或相应用途的诊断内。"]
    if "gradients" in c:
        g=c["gradients"]
        lines+=["",f"[事实] 网络 AD 与 FE 真切线的有效方向共 {g['effective']}/{g['evaluable']}，反向 {g['negative']}，近零预测 {g['near_zero']}，余弦均值 {g['cosine_mean']}。强弱按 d=0.10 的 FE 增量判定。[分层明细]({p}/gradient_summary.csv)单列固定载 M 和域外联动 G。"]
    if "regressions" in c:
        g=c["regressions"]
        lines+=["",f"[事实] 普通网络零载最大偏差为 {g['max_zero_u']:.5g} m 和 {g['max_zero_N']:.5g} N。零载有限、重编号一致及梯度实现自洽不能证明严格线性。"]
    lines+=["","[推断] 仅支持本次开发单种子和单一连接族上的已测项目。单图记忆、总量、微小增量、导数实现与反演可用性须分别解读。","",
       "[建议] 保留 Exact-FE 作为真值基准。任何代理反演、扩库和新实验均需另行安排。","",
       "[待确认] 提交主审、独立复核及 PI 裁决。本单到此停止。"]
    return "\n".join(lines)+"\n"


def observed(run):
    return {p.relative_to(run).as_posix():sha(p) for p in sorted(run.rglob("*"))
            if p.is_file() and p!=run/"gate.json"}


def close(run,out,book,common,inputs,c,authority):
    book.reserve(out.name,{"cpu_s":180},100*MIB)
    start=book.start(out.name)
    try:
        out.mkdir(exist_ok=False)
        state=book.snapshot()
        for src,dst in (("report.md","pilot_summary.md"),("failures.csv","failures.csv")):
            ctl.write(out/dst,(run/src).read_bytes())
        ctl.write(out/"apdl_budget_ledger.csv",(PRIOR/"apdl_budget_ledger.csv").read_bytes())
        ctl.dumped(out/"budget_at_entry.json",state)
        spent=state["spent"]
        events=[e for e in book.events if e["kind"]=="settle" and
                (e["run"]==run.name or e["run"].startswith(run.name+"-"))]
        ctl.table(out/"stage_charges.csv",[dict(event=e["seq"],stage=e["run"],**e["actual"]) for e in events])
        cpu,gpu=[sum(e["actual"].get(k,0) for e in events) for k in ("cpu_s","gpu_s")]
        ctl.write(out/"budget.md",f"""# P2.3-Sanity 资源记录

[事实] 本运行 CPU {cpu:.3f} s，单卡 GPU 任务墙钟 {gpu:.3f} s，含进程启动、同步、验证与失败。父进程等待不重复计时。见[逐段结算](stage_charges.csv)。GPU 工作者另记同步区间和峰值。未新增 MAPDL 或 MST。

[事实] 交付汇总前全工单 CPU {spent['cpu_s']:.3f}/14400 s，GPU {spent['gpu_s']:.3f}/7200 s，MAPDL {spent['mapdl_starts']}/15 次及 {spent['mapdl_s']:.3f}/2700 s。历史目录逻辑字节峰值 {state['disk_peak_bytes']:,}/4,294,967,296。汇总自身用 {out.name} 单独结算，最终值见[总账](../../_budget/budget_ledger.json)。

[事实] 历史 D 的 36 个母组、298 态和 625 个主直解仅计一次。原 12 进程、12 个静力段、87 个静力载荷步及 4 个同进程模态段，重试 0，许可等待 65.2 s。见[进程表](apdl_budget_ledger.csv)及[五档混合成本](../{PRIOR.name}/scale_resources.csv)。""")
        ctl.write(out/"reproduce_pilot_verify.ps1",ctl.retrieval_script(out))
        ctl.write(out/"reproduce_pilot_compute.ps1",ctl.retrieval_script(out,compute=True).replace(
                      "'p2_0'",f"'{TASK}', '--parent', '{REV.name}'"))
        items={r["path"]:r for r in inputs}
        for directory in (run,out):
            for p in sorted(directory.rglob("*")):
                if p.is_file():
                    r=ref(p)
                    items[r["path"]]=r
        from .revision import KEYS
        idx=[]
        for i,(k,r) in enumerate(sorted(items.items()),1):
            path=Path(k)
            origin="upstream"
            state="引用"
            if run.name in path.parts or out.name in path.parts:
                origin,state=run.name,common["technical_status"]
            elif TASK in path.parts:
                origin=path.parts[path.parts.index(TASK)+1]
                state=ctl.read_json(ctl.RUNS/TASK/origin/"gate.json")["technical_status"]
            idx.append(dict(evidence_id=f"E-{i:05d}",**r,metric_key=KEYS.get(path.name,"file"),
                       source_run=origin,status=state,review_date=""))
        ctl.table(out/"evidence_index.csv",idx)
        ctl.dumped(out/"manifest.json",common|dict(counts=c,rows=len(idx),index_sha256=sha(out/"evidence_index.csv"),
                   gate=ref(run/"gate.json"),authority=authority,created=ctl.now(),prior_summary=PRIOR.name))
    finally:
        book.settle(out.name,cpu_s=time.monotonic()-start)


def verify(folder,prior_checked=False):
    return _archive(folder,prior_checked)


def _archive(folder,prior_checked=False,*,active_book=None,identity_only=False):
    folder=Path(folder).resolve()
    record=ctl.read_json(folder/"manifest.json")
    run=ctl.RUNS/TASK/ctl.new_id(record["run_id"])
    out=ctl.RUNS/"summary"/ctl.new_id(record["summary_id"])
    require(folder in (run,out),"folder_binding")
    g=ctl.read_json(run/"gate.json")
    m=ctl.read_json(run/"manifest.json")
    s=ctl.read_json(out/"manifest.json")
    for r in (g,m,s):
        require(r["run_id"]==run.name and r["summary_id"]==out.name and r["version"]==VERSION and
                r["task"]==TASK and r["work_order_sha256"]==SPEC_DIGEST and r["parent"]==REV.name and
                r["technical_status"]==g["technical_status"] and r["authorize_next_task"] is False,"E_identity")
    require(s["gate"]==ref(run/"gate.json") and observed(run)==g["sealed_sha256"] and
            s["index_sha256"]==sha(out/"evidence_index.csv"),"E_hash")
    idx=read_table(out/"evidence_index.csv")
    expected={p.relative_to(ctl.ROOT).as_posix() for d in (run,out) for p in d.rglob("*") if p.is_file()
              and p not in (out/"manifest.json",out/"evidence_index.csv")}|{r["path"] for r in m["inputs"]}
    require(len(idx)==len(expected)==s["rows"]==len({r["evidence_id"] for r in idx}) and
            {r["path"] for r in idx}==expected,"E_index")
    for item in idx:
        p=ctl.ROOT/item["path"]
        require(p.resolve().is_relative_to(ctl.ROOT) and sha(p)==item["sha256"] and
                int(item["bytes"])==p.stat().st_size,"E_file "+str(p))
    c=ctl.read_json(run/"measurements.json")
    require(c==m["counts"]==s["counts"] and m["authority"]==s["authority"] and
            len(read_table(out/"failures.csv"))==c["failure_rows"],"E_counts")
    if not prior_checked:
        previous.verify(PRIOR)
    formal=False
    if m["authority"].get("archive_passed") is True:
        validate_launch(m["authority"],authorization(ctl.ROOT,APPROVAL,None,TASK),
                        launch_scope(run.name,out.name,g.get("retry_from")))
        formal=True
    else:
        from .revision import HISTORIES
        require((run.name,out.name,sha(run/"gate.json"),s["index_sha256"]) in HISTORIES,
                "E_unknown_unapproved_history")
    if g["technical_status"] in ("通过","受限通过"):
        if not identity_only:
            checks=saved(run,c)
            require("rechecked" not in c or c["rechecked"]==plain(checks),"E_stored_diagnostics")
            require(g["technical_status"]==("受限通过" if limited(c) else "通过"),"E_status")
    else:
        require(g["technical_status"]=="返工" and any((run/f).is_file() for f in
                    ("raw_exception.log","closing_exception.log")),"E_missing_failure")
    book=active_book or BudgetGuard(ctl.RUNS)
    if active_book is None:
        book.open()
    require(logical_bytes(ctl.RUNS)<=LIMITS["disk_bytes"] and all(v<=LIMITS[k] for k,v in book.spent().items()),
            "E_resources")
    for key in [r["event"] for r in c["steps"].values()]+[run.name+"-end",out.name]:
        require(sum(e["kind"]=="settle" and e["run"]==key for e in book.events)==1,"E_settlement")
    return dict(run_id=run.name,summary_id=out.name,technical_status=g["technical_status"],files=len(idx),
                tests=c["tests_pass"],steps=list(c["steps"]),execution_archive_validated=formal,
                authoritative_acceptance=False,authorize_next_task=False)
