"""Compare equal-readout measurement arms using the Phase 2 APDL observations."""
from __future__ import annotations

import argparse
import json
import zlib
from dataclasses import dataclass
from math import comb
from pathlib import Path
from statistics import NormalDist

import numpy as np

from pilot_models import LEVELS, SEED, groups
from physics import AxialFE, relative_error
from run_phase1 import save_json
from usrp import input_view

CAL_DRAWS = 48
TEST_DRAWS = 16
MEMBER_BUDGET = 5
REGION_BUDGET = 3


@dataclass(frozen=True)
class Plan:
    name: str
    arm: str
    nodes: int = 6
    layout: str = "spatial"
    current: float = .01
    reference: float = .01
    frequency: bool = False
    detector: str = "energy"
    project_nuisance: bool = False


PLANS = (
    Plan("one_Z", "one"),
    Plan("three_components", "components"),
    Plan("three_loads_Z", "loads"),
    Plan("three_repeats_Z", "repeats"),
    Plan("all_components_all_loads", "full"),
    Plan("three_components_guided", "components", layout="guided"),
    Plan("three_components_3_nodes", "components", nodes=3),
    Plan("three_components_9_nodes", "components", nodes=9),
    Plan("three_components_0p5pct_each", "components", current=.005, reference=.005),
    Plan("three_components_2pct_each", "components", current=.02, reference=.02),
    Plan("three_components_reference_only", "components", current=0.),
    Plan("three_components_current_only", "components", reference=0.),
    Plan("three_components_plus_frequency", "components", frequency=True),
    Plan("six_nodes_three_loads_components", "combined"),
    Plan("six_nodes_three_loads_matched", "combined", detector="matched"),
    Plan("six_nodes_three_loads_projected", "combined", detector="matched", project_nuisance=True),
)
PRIMARY = ("three_components", "three_loads_Z", "three_repeats_Z")
NUISANCE = (*PRIMARY, "six_nodes_three_loads_components", "six_nodes_three_loads_matched",
            "six_nodes_three_loads_projected")
NORMAL = NormalDist()
ORACLE_CUTOFF = NORMAL.inv_cdf(.95)


def load_record(folder, case_id):
    return json.loads((folder / case_id / "usrp.json").read_text(encoding="utf-8"))


def response_vector(record, model):
    view = input_view(record)
    reading = view["observations"]
    rows = {load["load_case_id"]: load["channels"] for load in reading["static"]}
    displacement = []
    for load in model.loads:
        values = {(c["node"], tuple(c["axis"])): c["value"] for c in rows[load.id]}
        displacement.append([values[node, tuple(axis)] for node in model.nodes for axis in np.eye(3)])
    return np.r_[np.array(displacement).ravel(),
                 [mode["frequency_hz"] for mode in reading["modes"]]]


class Forward:
    """Low-rank exact axial response plus independent healthy-model derivatives."""
    def __init__(self, group):
        model = group.cases[0].model
        self.model = model
        self.fe = fe = AxialFE(group.cases[0])
        self.rows = len(model.nodes) * 3
        self.mode_count = model.n_modes
        self.member_ids = [element.member_id for element in model.elements]
        self.index = {member: i for i,member in enumerate(self.member_ids)}
        self.regions = sorted(set(group.regions.values()))
        self.region_indices = [np.array([i for i,m in enumerate(self.member_ids) if group.regions[m]==region])
                               for region in self.regions]
        compatible = fe.compatibility @ fe.free
        self.influence = influence = np.linalg.solve(fe.reduced, compatible.T)
        self.flexibility = compatible @ influence
        self.gain = fe.free @ influence
        self.baseline = np.stack([fe.static(load)[0].ravel() for load in model.loads])
        self.stretch = fe.compatibility @ self.baseline.T
        k = fe.axial_stiffness
        static = (self.gain[None,:,:] * (k[:,None] * self.stretch).T[:,None,:]).reshape(
            len(model.loads)*self.rows,len(k))
        freq, modes = fe.modal()
        freq, modes = freq[:model.n_modes], modes[:,:model.n_modes]
        self.frequency = freq
        modal_strain = fe.compatibility @ modes
        modal_mass = []
        for element in model.elements:
            i,j = [fe.rows[node] for node in element.nodes]
            length = np.linalg.norm(np.subtract(model.nodes[element.nodes[1]],model.nodes[element.nodes[0]]))
            a,b = modes[3*i:3*i+3],modes[3*j:3*j+3]
            modal_mass.append(element.density*element.area*length/3*(a*a+b*b+a*b).sum(axis=0))
        omega2 = (2*np.pi*freq)**2
        modal_j = .5*freq*(np.asarray(modal_mass) - k[:,None]*modal_strain**2/omega2)
        self.derivative = np.vstack((static,modal_j.T))
        self.scale = np.r_[np.repeat(np.sqrt(np.mean(self.baseline**2,axis=1)),self.rows),freq]

    def displacement(self, losses):
        if not losses:
            return self.baseline.copy()
        idx = [self.index[member] for member in losses]
        drop = self.fe.axial_stiffness[idx] * np.array(list(losses.values()))
        correction = np.linalg.solve(np.diag(1/drop) - self.flexibility[np.ix_(idx,idx)],self.stretch[idx])
        return self.baseline + (self.gain[:,idx] @ correction).T

    def softened_support(self):
        """Release the busiest Z restraint into a finite ground spring."""
        fe = self.fe
        loads = self.model.loads
        reactions = np.stack([fe.static(load)[1].ravel() for load in loads])
        vertical = [3*fe.rows[r.node]+2 for r in self.model.restraints if r.axis == (0.,0.,1.)]
        j = max(vertical,key=lambda idx: np.linalg.norm(reactions[:,idx]))
        cross = fe.free.T @ fe.stiffness[:,j]
        flexibility = np.linalg.solve(fe.reduced,cross)
        relative_stiffness = 10*float(np.median(fe.axial_stiffness))
        residual_stiffness = fe.stiffness[j,j] - cross @ flexibility
        motion = -reactions[:,j]/(relative_stiffness+residual_stiffness)
        direction = np.eye(fe.n)[:,j] - fe.free @ flexibility
        return self.baseline+motion[:,None]*direction, {"node":fe.nodes[j//3],"spring_n_m":relative_stiffness}

    def nuisance_signals(self):
        softened, support = self.softened_support()
        zeros = np.zeros(self.mode_count)
        return {
            "support_softening": np.r_[(softened-self.baseline).ravel(), zeros],
            "load_plus_5pct": np.r_[.05*self.baseline.ravel(), zeros],
            "reference_plus_1pct": np.r_[-.01*self.baseline.ravel(), zeros],
        }, support


def spatial_nodes(forward, count):
    model = forward.model
    restrained = {r.node for r in model.restraints}
    eligible = np.array([i for i,node in enumerate(model.nodes) if node not in restrained])
    xyz = np.array(list(model.nodes.values()))[eligible]
    normalized = (xyz-xyz.min(axis=0))/np.maximum(np.ptp(xyz,axis=0),1e-9)
    middle = normalized.mean(axis=0)
    result = [int(np.argmin(np.linalg.norm(normalized-middle,axis=1)))]
    distances = np.linalg.norm(normalized[:,None,:]-normalized[None,:,:],axis=2)
    while len(result)<min(count,len(eligible)):
        result.append(int(np.argmax(distances[:,result].min(axis=1))))
    return eligible[result]


def guided_nodes(forward, count):
    """Greedy information gain using only the healthy vertical-load sensitivities."""
    model = forward.model
    restrained = {r.node for r in model.restraints}
    nodes = [i for i,node in enumerate(model.nodes) if node not in restrained]
    j = .20*forward.derivative[:forward.rows]/(.01*forward.scale[0])
    _,_,directions = np.linalg.svd(j,full_matrices=False)
    reduced = (j @ directions[:min(12,len(directions))].T).reshape(len(model.nodes),3,-1)
    gram = np.einsum("nki,nkj->nij",reduced,reduced)
    information = np.eye(gram.shape[1])
    selected = []
    for _ in range(min(count,len(nodes))):
        best = max(nodes,key=lambda n: float(np.linalg.slogdet(information+gram[n])[1]))
        information += gram[best]
        selected.append(best)
        nodes.remove(best)
    return np.array(selected)


class Survey:
    """Represent directional readouts, repeat IDs, and the full paired noise covariance."""
    def __init__(self, forward, plan):
        self.forward, self.plan = forward, plan
        self.nodes = nodes = (guided_nodes(forward,plan.nodes) if plan.layout=="guided"
                              else spatial_nodes(forward,plan.nodes))
        row_count = forward.rows
        z = 3*nodes+2
        xyz = np.array([3*i+d for i in nodes for d in range(3)])
        if plan.arm=="one":
            indices, repetitions = z, np.zeros(len(z),dtype=int)
        elif plan.arm=="components":
            indices, repetitions = xyz, np.zeros(len(xyz),dtype=int)
        elif plan.arm=="combined":
            indices = np.concatenate([xyz+j*row_count for j in range(3)])
            repetitions = np.zeros(len(indices),dtype=int)
        elif plan.arm in ("loads","repeats"):
            indices = np.concatenate([z+j*row_count if plan.arm=="loads" else z for j in range(3)])
            repetitions = np.repeat(np.arange(3),len(z)) if plan.arm=="repeats" else np.zeros(len(indices),dtype=int)
        elif plan.arm=="full":
            fixed = {3*forward.fe.rows[r.node]+int(np.argmax(np.abs(r.axis))) for r in forward.model.restraints}
            indices = np.array([j*row_count+i for j in range(3) for i in range(row_count) if i not in fixed])
            repetitions = np.zeros(len(indices),dtype=int)
        else:
            raise ValueError(plan.arm)
        current, reference = np.full(len(indices),plan.current), np.full(len(indices),plan.reference)
        if plan.frequency:
            indices=np.r_[indices,np.arange(3*row_count,len(forward.scale))]
            repetitions=np.r_[repetitions,np.zeros(forward.mode_count,dtype=int)]
            current=np.r_[current,np.full(forward.mode_count,.002)]
            reference=np.r_[reference,np.full(forward.mode_count,.002)]
        covariance=np.diag(current**2)+(indices[:,None]==indices[None,:])*reference[:,None]*reference[None,:]
        eig,basis=np.linalg.eigh(covariance)
        if min(eig)<=0:
            raise ValueError(f"Singular survey covariance for {plan.name}")
        self.whitener=(basis/np.sqrt(eig))@basis.T
        self.indices,self.repetitions=indices,repetitions
        self.current,self.reference=current,reference
        self.scale=forward.scale[indices]
        if plan.project_nuisance:
            offsets, _ = forward.nuisance_signals()
            signatures = np.column_stack([self.noiseless(delta) for delta in offsets.values()])
            basis, singular, _ = np.linalg.svd(signatures,full_matrices=False)
            span = basis[:,singular>singular[0]*1e-10]
            self.whitener -= span@(span.T @ self.whitener)
        self.matrix=self.whitener@(forward.derivative[indices]/self.scale[:,None])
        self.norms=np.linalg.norm(self.matrix,axis=0)
        self.directions=self.matrix/np.maximum(self.norms,1e-30)
        self.exact_bank=None

    def noiseless(self, response_delta):
        return self.whitener @(response_delta[self.indices]/self.scale)

    def draws(self, response_delta, group_id, state_id, n):
        ncols=len(self.forward.scale)
        ref_rng=np.random.default_rng(SEED+zlib.crc32((group_id+"/reference").encode()))
        cur_rng=np.random.default_rng(SEED+zlib.crc32((group_id+"/"+state_id).encode()))
        ref=ref_rng.standard_normal((n,ncols))
        cur=cur_rng.standard_normal((n,3,ncols))
        analog=(response_delta[self.indices]/self.scale + self.current*cur[:,self.repetitions,self.indices]
                - self.reference*ref[:,self.indices])
        return analog @ self.whitener.T

    def alarm_scores(self, whitened_draws):
        if self.plan.detector == "matched":
            return np.max(whitened_draws @ self.directions,axis=1)
        # Standardize the null energy so geometries with different numbers of readouts can share a cutoff.
        channels = len(self.indices)
        return (np.linalg.norm(whitened_draws, axis=1)**2-channels)/np.sqrt(2*channels)

    def diagnostics(self):
        usable = self.norms>1e-10
        coherence=self.directions.T @ self.directions
        upper=np.triu(usable[:,None]&usable[None,:],1)
        singular=np.linalg.svd(.20*self.matrix,compute_uv=False)
        return {"numerical_rank":int(np.linalg.matrix_rank(self.matrix)),
                "rank_at_20pct_one_noise_sd":int(np.count_nonzero(singular>=1.)),
                "directional_pairs_cos_ge_0p995":int(np.count_nonzero((coherence>=.995)&upper)),
                "active_pair_count":int(upper.sum()),"zero_sensitivity_members":int((~usable).sum()),
                "median_severity_one_noise_sd":float(np.median(1/np.maximum(self.norms,1e-30))),
                "scalar_readings":len(self.indices),
                "sensor_node_ids":[list(self.forward.model.nodes)[i] for i in self.nodes] if self.plan.arm!="full"
                else list(self.forward.model.nodes)}

    def rank(self, y):
        chosen=[]
        remaining=set(np.flatnonzero(self.norms>1e-10))
        residual=y
        while remaining and len(chosen)<MEMBER_BUDGET:
            scores=self.directions.T @ residual
            pick=max(remaining,key=lambda i:(scores[i],-i))
            if scores[pick]<=0:
                break
            chosen.append(pick)
            remaining.remove(pick)
            selected=self.matrix[:,chosen]
            coefficients=np.clip(np.linalg.lstsq(selected,y,rcond=None)[0],0.,.65)
            residual=y-selected@coefficients
        if chosen:
            scores=self.directions.T @ y
            pooled=[max(scores[idx]) for idx in self.forward.region_indices]
            regional_rank=np.argsort(-np.array(pooled),kind="stable")[:REGION_BUDGET]
        else:
            regional_rank=[]
        return [self.forward.member_ids[m] for m in chosen], [self.forward.regions[r] for r in regional_rank]

    def exact_single(self,y,members):
        if self.plan.frequency:
            raise ValueError("Exact rerank is a displacement-only check")
        if self.exact_bank is None:
            self.exact_bank={}
        best=(float(np.linalg.norm(y)), None, 0.)
        for member in members:
            if member not in self.exact_bank:
                trials=[self.forward.displacement({member:ratio})-self.forward.baseline for ratio in LEVELS]
                self.exact_bank[member]=np.array([self.noiseless(delta.ravel()) for delta in trials])
            residual=np.linalg.norm(self.exact_bank[member]-y[None,:],axis=1)
            pos=int(np.argmin(residual))
            if residual[pos]<best[0]:
                best=float(residual[pos]),member,LEVELS[pos]
        return best


def summarize_observations(rows):
    healthy=[row for row in rows if row["count"]==0]
    damaged=[row for row in rows if row["count"]>0]

    def summarize_damage(block):
        trials=sum(row["trials"] for row in block)
        accepted=sum(row["alarms"] for row in block)
        member=sum(row["member_hits"] for row in block)
        region=sum(row["region_hits"] for row in block)
        random_regions=sum(row["random_region_hits_expected"] for row in block)
        return {"trials":trials,"accepted":accepted,
                "accept_rate":accepted/trials if trials else None,
                "member_effective_coverage":member/trials if trials else None,
                "region_effective_coverage":region/trials if trials else None,
                "random_region_effective_coverage":random_regions/trials if trials else None,
                "member_coverage_if_accepted":member/accepted if accepted else None,
                "region_coverage_if_accepted":region/accepted if accepted else None}
    return {"healthy_trials":sum(row["trials"] for row in healthy),
            "healthy_alarm_rate":sum(row["alarms"] for row in healthy)/sum(row["trials"] for row in healthy),
            "damaged":summarize_damage(damaged),
            "damage_counts":{str(k):summarize_damage([row for row in damaged if row["count"]==k])
                             for k in (1,2,3)}}


def uniform_containment(universe, budget, targets):
    if targets > budget:
        return 0.
    return comb(min(universe,budget),targets) / comb(universe,targets)


def bootstrap_group_mean(values, salt):
    arr=np.asarray(values,dtype=float)
    random=np.random.default_rng(SEED+salt)
    draws=arr[random.integers(0,len(arr),size=(2000,len(arr)))].mean(axis=1)
    return {"mean":float(arr.mean()),"interval_95":np.quantile(draws,[.025,.975]).tolist(),"groups":len(arr)}


def evaluate_group(group, forward, data_root, thresholds):
    folder=data_root/group.id
    records={case.id:load_record(folder,case.id) for case in group.cases}
    observed={key:response_vector(rec,forward.model) for key,rec in records.items()}
    reference=observed[group.cases[0].id]
    model_error={}
    for case in group.cases:
        truth=case.area_losses
        expected=forward.displacement(truth).ravel()
        error=relative_error(expected,observed[case.id][:len(expected)])
        if error>1e-7:
            raise ValueError(f"Analytical low-rank displacement mismatch for {case.id}")
        model_error[case.id]=error
    results={}
    for plan in PLANS:
        survey=Survey(forward,plan)
        cutoff=thresholds[plan.name]
        rows=[]
        exact=[]
        intermediate=[]
        for case in group.cases:
            # Ground truth is used below to score candidates, independently of the ranking.
            true_members=set(case.area_losses)
            true_regions={group.regions[member] for member in true_members}
            delta=observed[case.id]-reference
            noisy=survey.draws(delta,group.id,case.id,TEST_DRAWS)
            alarm=survey.alarm_scores(noisy)>cutoff
            member_hits=region_hits=0
            for y,flag in zip(noisy,alarm):
                if not flag or not true_members:
                    continue
                ids,regions=survey.rank(y)
                member_hits += true_members.issubset(ids)
                region_hits += true_regions.issubset(regions)
            result={"case_id":case.id,"count":len(true_members),"trials":TEST_DRAWS,
                    "alarms":int(alarm.sum()),"member_hits":int(member_hits),"region_hits":int(region_hits),
                    "random_region_hits_expected":float(alarm.sum())*uniform_containment(
                        len(forward.regions),REGION_BUDGET,len(true_regions))}
            if true_members:
                snr=float(np.linalg.norm(survey.noiseless(delta)))
                result["known_signal_snr"]=snr
                result["known_signal_ideal_detection_probability"]=NORMAL.cdf(snr-ORACLE_CUTOFF)
            if case.id.endswith("_intermediate"):
                intermediate.append(result)
            else:
                rows.append(result)
            if plan.name in PRIMARY and len(true_members)==1 and not case.id.endswith("_intermediate"):
                ids,_=survey.rank(noisy[0])
                best=survey.exact_single(noisy[0],ids)
                noiseless=survey.noiseless(delta)
                ideal_ids,_=survey.rank(noiseless)
                ideal=survey.exact_single(noiseless,ideal_ids)
                exact.append({"case_id":case.id,"first_draw_alarm":bool(alarm[0]),
                              "noisy_member":best[1],"noisy_ratio":best[2],"noisy_residual":best[0],
                              "noisy_top1_correct":best[1] in true_members,
                              "noiseless_top1_correct":ideal[1] in true_members,
                              "noiseless_residual":ideal[0]})
        row={"alarm_cutoff":cutoff,"detector":plan.detector,"diagnostics":survey.diagnostics(),
             "metrics":summarize_observations(rows),"states":rows}
        if exact:
            row["exact_single_check"]=exact
        if intermediate:
            row["out_of_grid_severity"]=intermediate
        if plan.name in NUISANCE:
            nuisance, support = forward.nuisance_signals()
            effects={}
            nuisance_vectors=[]
            for key,delta in nuisance.items():
                response=survey.noiseless(delta)
                nuisance_vectors.append(response)
                matches=survey.directions.T @ response/max(np.linalg.norm(response),1e-30)
                rank=int(np.argmax(matches))
                y=survey.draws(delta,group.id,group.cases[0].id,TEST_DRAWS)
                effects[key]={"healthy_alarm_rate":float(np.mean(survey.alarm_scores(y)>cutoff)),
                              "white_signal_norm":float(np.linalg.norm(response)),
                              "highest_damage_fingerprint_cosine":float(matches[rank]),
                              "most_confused_member":forward.member_ids[rank]}
            row["nuisance_healthy"]=effects
            row["softened_support"]=support
            if not plan.project_nuisance:
                basis, singular, _ = np.linalg.svd(np.column_stack(nuisance_vectors),full_matrices=False)
                rank = int(np.count_nonzero(singular > singular[0]*1e-10))
                span = basis[:,:rank]
                orthogonal = survey.matrix-span@(span.T@survey.matrix)
                norm_fraction = np.linalg.norm(orthogonal,axis=0)/np.maximum(survey.norms,1e-30)
                row["nuisance_projection"] = {
                    "independent_nuisance_directions":rank,
                    "median_damage_signature_fraction_after_projection":float(
                        np.median(norm_fraction[survey.norms>1e-10])),
                    "rank_at_20pct_one_noise_sd_after_projection":int(
                        np.count_nonzero(np.linalg.svd(.20*orthogonal,compute_uv=False)>=1.)),
                }
        results[plan.name]=row
    return {"family":forward.model.family,"subtype":group.subtype,"role":group.role,"nodes":len(forward.model.nodes),
            "members":len(forward.member_ids),"regions":len(forward.regions),
            "low_rank_apdl_max_relative_difference":max(model_error.values()),"plans":results}


def summarize_families(results):
    report={}
    for family in ("space_truss","double_layer_grid"):
        group_ids=[g for g,row in results.items() if row["family"]==family and row["role"]=="evaluation"]
        report[family]={}
        for plan in PLANS:
            selected=[results[g]["plans"][plan.name] for g in group_ids]
            flags=[row["metrics"] for row in selected]
            outcome={metric:bootstrap_group_mean([m["damaged"][metric] for m in flags],index+1)
                     for index,metric in enumerate(("accept_rate","member_effective_coverage","region_effective_coverage",
                                                    "random_region_effective_coverage"))}
            outcome["healthy_alarm_rate"]=bootstrap_group_mean([m["healthy_alarm_rate"] for m in flags],4)
            outcome["candidate_coverage_if_accepted"]={}
            for scale in ("member","region"):
                n=sum(m["damaged"]["accepted"] for m in flags)
                cover=sum(row[f"{scale}_hits"] for entry in selected for row in entry["states"])
                outcome["candidate_coverage_if_accepted"][scale]=cover/n if n else None
            diags=[entry["diagnostics"] for entry in selected]
            outcome["diagnostic_means"]={k:float(np.mean([d[k] for d in diags]))
                  for k in ("rank_at_20pct_one_noise_sd","directional_pairs_cos_ge_0p995",
                            "active_pair_count","median_severity_one_noise_sd")}
            outcome["oracle_ideal_detection_probability"] = float(np.mean([
                row["known_signal_ideal_detection_probability"] for entry in selected
                for row in entry["states"] if row["count"]]))
            if plan.name in NUISANCE:
                outcome["nuisance_alarm_rate"]={k:float(np.mean([entry["nuisance_healthy"][k]["healthy_alarm_rate"]
                      for entry in selected])) for k in selected[0]["nuisance_healthy"]}
            if plan.name in PRIMARY:
                exact=[item for entry in selected for item in entry["exact_single_check"]]
                outcome["single_candidate_exact_check"]={"cases":len(exact),
                     "first_draw_top1_correct":sum(row["noisy_top1_correct"] for row in exact),
                     "noiseless_top1_correct":sum(row["noiseless_top1_correct"] for row in exact)}
            if "nuisance_projection" in selected[0]:
                outcome["nuisance_projection_means"] = {
                    k: float(np.mean([entry["nuisance_projection"][k] for entry in selected]))
                    for k in selected[0]["nuisance_projection"]
                }
            report[family][plan.name]=outcome
        contrasts={}
        for option,base in (("three_loads_Z","three_components"),("three_loads_Z","three_repeats_Z"),
                            ("three_components_guided","three_components")):
            outcome={}
            for metric in ("member_effective_coverage","region_effective_coverage"):
                outcome[metric]=bootstrap_group_mean([
                    results[g]["plans"][option]["metrics"]["damaged"][metric]-
                    results[g]["plans"][base]["metrics"]["damaged"][metric] for g in group_ids],9)
            contrasts[option+"_minus_"+base]=outcome
        report[family]["paired_contrasts"]=contrasts
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads((args.data/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"]!="passed":
        raise RuntimeError("The pilot APDL manifest must pass before analysis")
    specs=list(groups())
    contexts={group.id:Forward(group) for group in specs}
    thresholds={}
    for family in ("space_truss","double_layer_grid"):
        calibration=[group for group in specs if group.cases[0].model.family==family and group.role=="calibration"]
        thresholds[family]={}
        for plan in PLANS:
            scores=[]
            for group in calibration:
                model=contexts[group.id]
                survey=Survey(model,plan)
                y=survey.draws(np.zeros_like(model.scale),group.id,group.cases[0].id,CAL_DRAWS)
                scores.extend(survey.alarm_scores(y))
            index=int(np.ceil(.95*(len(scores)-1)))
            thresholds[family][plan.name]=float(np.partition(scores,index)[index])
    evaluations={}
    for group in specs:
        if group.role=="calibration":
            continue
        family=group.cases[0].model.family
        if family=="airport_style_roof":
            family="double_layer_grid"
        evaluations[group.id]=evaluate_group(group,contexts[group.id],args.data,thresholds[family])
        print(f"Observed {group.id}",flush=True)
    result={"calibration_draws_per_group":CAL_DRAWS,"test_draws_per_case":TEST_DRAWS,
            "member_budget":MEMBER_BUDGET,"region_budget":REGION_BUDGET,
            "plans":[vars(plan) for plan in PLANS],"thresholds":thresholds,"groups":evaluations,
            "families":summarize_families(evaluations)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save_json(args.output,result)


if __name__=="__main__":
    main()
