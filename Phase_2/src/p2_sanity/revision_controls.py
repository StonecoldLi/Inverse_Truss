"""Stable inventory of E evidence repair fixtures. No real model execution."""
from functools import lru_cache
from pathlib import Path
from .. import pilot as ctl
from ..p2_schema.gate_guard import (GateError,validate_approval,VERSION,LIMITS,WRITE_AREAS,
                                    SPEC,SPEC_DIGEST,SANITY_TASK as TASK)
from ..p2_schema.budget_guard import BudgetGuard,BudgetError,logical_bytes
from . import run_sanity as engine,dataset

PLAN={
    "governance":{
        "A1_valid":"bound","A1_new_uuid":"E_approval","A1_D_only":"approval_scope_missing",
        "A1_missing_review":"approval_review_binding","A1_unbound_retry":"E_run_or_retry_scope",
        "A1_wrong_parent_hash":"E_run_or_retry_scope","A1_wrong_index":"E_run_or_retry_scope",
        "A1_wrong_limits":"E_approval","B6_1201_seconds":"full_request_budget",
        "B6_1290_seconds":"reserved","B6_interruption":"budget_unsettled",
        "B6_final_event":"peak_covers_tree"},
    "diagnostic":{
        "B3_only_weak":"limited","B3_zero_effective":"limited","B3_near_zero":"limited",
        "B3_V_empty":"limited","B3_B_empty":"limited","B3_R_empty":"no_false_restriction",
        "C1_hit":"separate","C1_miss":"separate","C1_web":"separate"},
    "pairs":{
        "pair_duplicate":"pair_duplicate","pair_healthy_swap":"pair_identity",
        "pair_false_win":"pair_error:u_delta_rel","pair_joint_flip":"pair_win:joint_win",
        "pair_strength_flip":"pair_label:u_strong","snapshot_empty":"snapshot_coverage",
        "pair_nonfinite":"pair_nonfinite_or_negative","V_drop_dual":"incomplete_selection",
        "V_failed_dual":"incomplete_selection","V_all_missing":"incomplete_selection"},
    "vectors":{
        "A2_gradient_duplicate":"gradient_duplicate","A2_gradient_nonfinite":"gradient_nonfinite",
        "A2_gradient_false":"gradient_hard_status","A2_renumbering_limit":"renumbering_limit",
        "A2_single_prediction":"single_vector:h_u_rel"},
    "records":{
        "A2_inventory_duplicate":"E_inventory_keys","B1_registry_missing":"E_registry_pin",
        "B1_registry_reason":"E_registry_pin","A2_access_empty":"E_access_empty",
        "A2_profile_empty":"E_profile_header","A2_S5_empty":"E_profile_steps_S5",
        "A2_S5_short":"E_profile_steps_S5","A2_S5_nonfinite":"E_profile_nonfinite_S5",
        "B1_forbidden_s03_H":"forbidden_state","B1_forbidden_s08_H":"forbidden_state",
        "B1_no_inputs":"prediction_before_input","B1_early_target":"target_before_prediction",
        "B1_reuse_target":"target_before_prediction",
        "B1_label_replacement":"equal:24_features+initial+optimizer+1200_batches+200_V+2_selections"}
}


def registry():
    return [dict(case_id=key,layer=group,fixture=key,cohort="E_revision_1",expected=reason)
            for group,cases in PLAN.items() for key,reason in cases.items()]


def _reject(fn):
    try:
        fn()
    except (GateError,BudgetError) as exc:
        return str(exc)
    return "escaped"


def governance(tmp):
    # Synthetic positive control never goes to the launch controller.
    scope=dict(run_id="fixture",summary_id="summary",parent="D",parent_sha256="A"*64,
               index_sha256="B"*64,retry_from=None,retry_gate_sha256=None)
    valid=dict(task=TASK,mode="record_validated",archive_passed=True,limits=LIMITS,sanity_runs=[scope])
    spec=dict(path=SPEC.as_posix(),sha256=SPEC_DIGEST,bytes=68648)
    reviews=[dict(present=True,sha256=k*64) for k in "AB"]
    sample=dict(decision="APPROVED",version=VERSION,work_order=spec,reviews=reviews,
                limits=LIMITS,write_areas=WRITE_AREAS,tasks=[TASK],hard_stop=True,pi="fixture",
                date="fixture",origin="fixture")
    validate_approval(sample,spec,reviews,TASK)
    assert engine.validate_launch(valid,valid,scope)
    results={"A1_valid":"bound",
      "A1_new_uuid":_reject(lambda:engine.validate_launch(valid|{"session":{"request_reference":"fresh"}},valid,scope)),
      "A1_D_only":_reject(lambda:validate_approval(sample|{"tasks":["p2_2a"]},spec,reviews,TASK)),
      "A1_missing_review":_reject(lambda:validate_approval(sample,spec,reviews[1:],TASK)),
      "A1_unbound_retry":_reject(lambda:engine.validate_launch(valid,valid,scope|dict(retry_from="other",retry_gate_sha256="C"*64))),
      "A1_wrong_parent_hash":_reject(lambda:engine.validate_launch(valid,valid,scope|dict(parent_sha256="C"*64))),
      "A1_wrong_index":_reject(lambda:engine.validate_launch(valid,valid,scope|dict(index_sha256="C"*64))),
      "A1_wrong_limits":_reject(lambda:engine.validate_launch(valid|dict(limits={}),valid,scope)),
      "B6_1201_seconds":_reject(lambda:engine.check_capacity(dict(cpu_s=14400-1201,gpu_s=0)))}
    engine.check_capacity(dict(cpu_s=14400-1290,gpu_s=0))
    results["B6_1290_seconds"]="reserved"
    journal=tmp/"interrupted"
    with BudgetGuard(journal) as book:
        book.initialize()
        book.reserve("example",{"cpu_s":1},100)
        book.start("example")
    with BudgetGuard(journal) as book:
        results["B6_interruption"]=_reject(book.open)
        book.recover()
        book.open()
        assert book.spent()["cpu_s"]==1 and not book.pending()
        assert book.snapshot()["disk_peak_bytes"]>=logical_bytes(journal)
    results["B6_final_event"]="peak_covers_tree"
    return results


def diagnostic(run):
    results={}
    grad=dict(strong=1,evaluable=1,effective=1,near_zero=0,negative=0)
    rows=[dict(arm=a,role=r,joint_strong=1,joint_wins=1) for a in ("B0","B1") for r in "VB"]
    def test(g=grad,points=rows):
        return "limited" if engine.limited(dict(gradients=g,score=dict(best_scores=points))) else "no_false_restriction"
    for key,delta in (("only_weak",dict(strong=0)),("zero_effective",dict(effective=0)),
                      ("near_zero",dict(near_zero=1))):
        results["B3_"+key]=test(grad|delta)
    for role in "VBR":
        points=[r|dict(joint_strong=0,joint_wins=0) if r["role"]==role else r for r in rows]
        points.append(dict(arm="B0",role="R",joint_strong=0,joint_wins=0))
        results[f"B3_{role}_empty"]=test(points=points)
    roster=ctl.read_json(run/"data_audit.json")["pairs"]
    core=[r for k in "TVBR" for r in ctl.read_json(run/f"data_{k}.json")["pairs"]]
    for case,member,role in (("hit","1","upper_chord"),("miss","2","upper_chord"),("web","250","web")):
        anchor=roster[18]|dict(member_id=member,member_role=role,damaged=f"s00_M_{member}_2500")
        v,a,reg=dataset.audit_pairs(roster[:18]+[anchor]+roster[19:])
        assert a==dataset.anchor_pair(anchor) and len(core)==108 and reg==roster[-3:]
        assert len({x["damaged"] for x in v})+1==19 and len(dataset._tags(reg))==6
        assert (a["damaged"] in dataset._tags(core))==(case=="hit")
        results["C1_"+case]="separate"
    return results


@lru_cache(None)
def observed(group,tmp):
    from .revision import RUN
    from . import pair_recheck,record_recheck,vector_recheck
    if group=="governance":
        results=governance(Path(tmp))
    elif group=="diagnostic":
        results=diagnostic(RUN)
    else:
        module={"pairs":pair_recheck,"vectors":vector_recheck,"records":record_recheck}[group]
        results=module.controls(RUN,ctl.read_json(RUN/"measurements.json"))
    assert set(results)==set(PLAN[group]), (group,results)
    return results

