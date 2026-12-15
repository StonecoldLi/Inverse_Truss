from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

PHASE2 = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PHASE2))
from pilot_models import groups
from analyze_pilot import Forward, PLANS, PRIMARY, Survey
from benchmarks import Case
from physics import AxialFE


def test_design_sizes_and_no_mother_leakage():
    design=list(groups())
    assert len(design)==21 and len({group.id for group in design})==21
    assert sum(len(group.cases) for group in design)==170
    assert sum(group.role=="calibration" for group in design)==8
    assert sum(group.role=="evaluation" for group in design)==12
    roof=design[-1]
    assert roof.role=="external_diagnostic" and roof.geometry["two_skylight_cells"]
    assert len(roof.cases[0].model.nodes)>max(len(g.cases[0].model.nodes) for g in design[:-1])
    for group in design:
        assert all(case.model.id==group.id for case in group.cases)
        assert len(group.cases[0].model.loads)==3
        assert all(case.healthy_reference==group.cases[0].id for case in group.cases[1:])


def test_exact_rank_update_several_damage_members():
    design=list(groups())
    for group in (design[0],design[11],design[-1]):
        forward=Forward(group)
        for damaged in (group.cases[4],group.cases[7]):
            independently=AxialFE(damaged)
            expected=np.array([independently.static(load)[0].ravel() for load in damaged.model.loads])
            np.testing.assert_allclose(forward.displacement(damaged.area_losses),expected,
                                       rtol=1e-8,atol=1e-14)


def test_frequency_and_static_derivatives_against_finite_difference():
    group=next(groups())
    f=Forward(group)
    i=len(f.member_ids)//2
    ratio=1e-4
    perturbed=[]
    for sign in (1,-1):
        elements=tuple(replace(e,area=e.area*(1-sign*ratio)) if j==i else e
                       for j,e in enumerate(f.model.elements))
        solver=AxialFE(Case("finite_difference",replace(f.model,elements=elements)))
        state=np.array([solver.static(load)[0].ravel() for load in f.model.loads]).ravel()
        perturbed.append(np.r_[state,solver.modal()[0][:f.mode_count]])
    derivative=(perturbed[0]-perturbed[1])/(2*ratio)
    np.testing.assert_allclose(derivative,f.derivative[:,i],atol=1e-7,rtol=5e-4)


def test_equal_sensor_and_readout_budget_and_repeat_whitening():
    group=next(groups())
    f=Forward(group)
    surveys=[Survey(f,plan) for plan in PLANS if plan.name in PRIMARY]
    assert all(len(s.indices)==18 for s in surveys)
    assert all(np.array_equal(s.nodes,surveys[0].nodes) for s in surveys)
    assert [len(set(s.indices)) for s in surveys]==[18,18,6]
    repeat=surveys[-1]
    cov=np.eye(18)*.01**2+(repeat.indices[:,None]==repeat.indices[None,:])*.01**2
    np.testing.assert_allclose(repeat.whitener@cov@repeat.whitener.T,np.eye(18),atol=1e-12)
    y=repeat.draws(np.zeros_like(f.scale),group.id,"healthy",4000)
    np.testing.assert_allclose(np.cov(y.T),np.eye(18),atol=.10)


def test_soft_support_rank_update_against_fresh_solve():
    group=next(groups())
    f=Forward(group)
    actual,meta=f.softened_support()
    j=3*f.fe.rows[meta["node"]]+2
    constrained={3*f.fe.rows[b.node]+int(np.argmax(np.abs(b.axis))) for b in f.model.restraints}
    available=[i for i in range(f.rows) if i not in constrained or i==j]
    K=f.fe.stiffness.copy()
    K[j,j]+=meta["spring_n_m"]
    for i,load in enumerate(f.model.loads):
        rhs=np.zeros(f.rows)
        for action in load.actions:
            k=3*f.fe.rows[action.node]
            rhs[k:k+3]+=action.force
        u=np.zeros_like(rhs)
        u[available]=np.linalg.solve(K[np.ix_(available,available)],rhs[available])
        np.testing.assert_allclose(actual[i],u,atol=1e-14,rtol=1e-9)


def test_nuisance_projection_removes_known_offsets():
    group=next(groups())
    f=Forward(group)
    plan=next(p for p in PLANS if p.project_nuisance)
    s=Survey(f,plan)
    offsets,_=f.nuisance_signals()
    assert all(np.linalg.norm(s.noiseless(delta))<1e-10 for delta in offsets.values())
    assert np.linalg.norm(s.matrix)>0
