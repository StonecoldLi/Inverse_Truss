"""S3-02 1.2, evaluation only. Check frozen compact packets before any use of labels."""
from dataclasses import dataclass
from decimal import Decimal, localcontext
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import types

import numpy as np

BASE = Path(__file__).resolve().parent.parent/'v1_1'
PINS = {
    'integrals.py': '8e625b2b75696047c149d638d1eae9e1aa90f9eb8a75d7459177906c6c062298',
    'scorer.py': '49bf34bf8b17dea068966fbde902665662910eadd8affb8e6b4fa08082dfcaea',
    'evaluation/check_input.py': '480f9cea1b511ad3e9882adbab637c19ad674d434c3a28aedbfbd992fc3d9b1a'
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_checked():
    # Use a private package, including the pinned sibling integrals, even when 1.0
    # and 1.1 are both present in the workspace.
    package = '_s302_frozen11'
    mod = types.ModuleType(package)
    mod.__path__ = [str(BASE)]
    sys.modules[package] = mod
    parts = []
    for name, pin in PINS.items():
        path = BASE/name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == pin, 'version '+name)
        spec = importlib.util.spec_from_file_location(package+'.'+path.stem, path)
        sub = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = sub
        spec.loader.exec_module(sub)
        parts.append(sub)
    require(parts[1].evidence is parts[0].evidence, 'mixed module versions')
    return parts[1], parts[2]


scorer, guard = load_checked()


def real(x):
    return type(x) in (int, float) and math.isfinite(x)


@dataclass(frozen=True)
class Checked:
    submitted: float
    canonical: float
    independent: float
    head: tuple
    pre: tuple
    groups: tuple
    leader: object
    point: object
    members: int

    def compact(self):
        return dict(score=self.submitted, pre=list(self.pre), leader=self.leader,
                    point=self.point, groups=[list(g) for g in self.groups])


def inspect(row, logw, M):
    """Use all M weights. M is from the separate evaluator roster, never top-3."""
    w = np.asarray(logw, dtype=np.float64)
    require(type(M) is int and M > 0 and w.shape == (M,), 'member domain')
    require(isinstance(row, dict) and set(row) == {'pre','leader','groups','point','log_norm','score'},
            'unexpected compact packet')
    require(real(row['score']) and real(row['log_norm']) and
            (row['point'] is None or real(row['point'])), 'invalid number')
    guard.check_prediction(row,w)
    # Repeat the interface S3 expression, also using a separate math.fsum path.
    idx = np.argsort(-w,kind='mergesort')[:3]
    top = w[idx]
    head = tuple(float(z) for z in top if math.isfinite(z))
    canonical = float(scorer.logsumexp(top))
    independent = head[0]+math.log(math.fsum(math.exp(z-head[0]) for z in head))
    return Checked(row['score'], canonical, independent, head, tuple(row['pre']),
                   tuple(tuple(g) for g in row['groups']), row['leader'], row['point'], M)


def precise_side(head, cut):
    """Numerical second opinion only, not a proof for an underlying physical model.
    With one nonzero weight use the exact order of the two binary64 numbers.
    """
    if len(head) == 1:
        return head[0] > cut
    if head[0] >= cut:
        return True
    # Compare the shifted logsum to the shifted cut. If a very small gap cannot
    # be distinguished, fail closed rather than widening the operational cut.
    votes = []
    for digits in (64,112):
        with localcontext() as c:
            c.prec = digits
            x = [Decimal.from_float(float(z)) for z in head]
            t = Decimal.from_float(float(cut))-x[0]
            mass = sum(((z-x[0]).exp() for z in x), Decimal(0))
            diff = mass.ln()-t
            if abs(diff) < Decimal(10)**(8-digits):
                return None
            votes.append(diff > 0)
    return votes[0] if votes[0] == votes[1] else None


def side(p, cut):
    """Return the strict decision and a reason. No comparison tolerance on either line."""
    require(real(cut),'nonfinite cut')
    flags = [s > cut for s in (p.submitted,p.canonical,p.independent)]
    if flags[0] == flags[1] == flags[2]:
        return flags[0], 'agree'
    ref = precise_side(p.head,cut)
    if ref is None:
        return None, 'unresolved'
    # Never silently replace the submitted decision or the frozen binary64 rule.
    if ref == flags[0] == flags[1]:
        return ref, 'checked_high_precision'
    return None, 'contradiction' if ref != flags[0] else 'rounding_dispute'


def check_cut(packets, frozen, alpha=.04):
    """Audit a fixed healthy column only. Recalculation may never replace its line."""
    require(packets and all(isinstance(p,Checked) for p in packets), 'incomplete calibration')
    require(all(type(frozen[k]) is int for k in ('rank','n','equal','above')) and real(frozen['tau']),
            'malformed cut')
    fits = [scorer.calibrate([getattr(p,k) for p in packets], alpha)
            for k in ('submitted','canonical','independent')]
    for f in fits[:2]:
        require(all(f[k]==frozen[k] for k in f), 'calibration line or rank changed')
    # Compare partitions at each calculation's own order statistic. A last-bit
    # alternative at the pivot is *not* a new line for publishing decisions.
    for p in packets:
        codes = [(v > f['tau'], v == f['tau']) for v,f in
                 zip((p.submitted,p.canonical,p.independent),fits)]
        require(codes[0]==codes[1]==codes[2], 'calibration partition changed')
    return fits[2]['tau']


def assess(p, tau, update_tau=None, *, status='ok', stage=None, confirmed=None, allow_write=True):
    """Pre-release evaluator. Status, stage, permissions and confirmed alarm come
    from independent evaluator receipts. A hold stops the affected comparison.
    """
    up = tau if update_tau is None else update_tau
    require(real(tau) and real(up) and up>=tau, 'frozen lines')
    require(type(allow_write) is bool and (confirmed is None or type(confirmed) is bool),'receipt flags')
    require(stage in (None,'pre','during','post'), 'receipt stage')
    require(p is None or isinstance(p,Checked),'unchecked packet')
    pred = None if p is None else p.compact()
    if status in ('failed','over_budget'):
        state = scorer.release(pred,tau,up,status=status,stage=stage,confirmed=confirmed)
        return dict(**state, hold=None, alarm_check='receipt', update_check='forbidden')
    require(p is not None and status in ('ok','loc_R','mech_R','no_update'),'missing ranking or status')
    alarm, a = side(p,tau)
    update, b = side(p,up)
    if alarm is None or (confirmed is not None and confirmed!=alarm):
        # Unresolved contradiction, keep evidence of an already emitted alarm.
        return dict(status=status,alarm=True if confirmed is True else None,pre=list(p.pre),
                    issued=[],first=None,write=None,d_hat=0.,hold='alarm',
                    alarm_check=a if alarm is None else 'receipt_conflict',update_check=b)
    state = scorer.release(pred,tau,up,status=status,confirmed=confirmed,
                           allow_write=allow_write and update is True)
    return dict(**state,hold='update' if update is None else None,
                alarm_check=a,update_check=b)


def check_published(state, published):
    """Validate the actual release. Reject illegal records, never rewrite history."""
    require(state['hold'] is None, 'line unresolved')
    for k in ('alarm','status','pre','issued','first','write','d_hat'):
        require(k in published and type(published[k]) is type(state[k]) and published[k]==state[k],
                'publication mismatch '+k)
        if isinstance(state[k],list):
            require(all(type(i) is int for i in published[k]),'non-integral member')
