"""Validate the single, synthetic MST2025 multiload export in this directory."""
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TASK = ROOT.parent
sys.path.insert(0, str(TASK))
from parse_mst_sample import (
    INPUT, a3a, blocks, build_model, check_displayed, display_numbers,
    flip_vector_axis, read_gravity, read_grd_blocks, require, tab,
)
from reconcile_mst_three_way import (
    SCRATCH, apdl_model_metadata, apdl_output, ascii_scratch, balance,
    compare, free_reaction_gate, pair_results, run_job, sparse_results,
)
from verify_multiload_three_way import SparseTruss
import numpy as np

BASIC = ("SW", "G_roof", "Q1", "Q2", "W1", "W2", "W3", "W4")
GROUP_LOADS = {
    "/LIVELOAD/": {1: "Lr", 2: "S_half"},
    "/WINDLOAD/": dict(enumerate(a3a.BASIS[2:6], 1)),
}
NODE_TYPE = "other"
G = 9.8
PAIR_CASE = "C7"


def text_results(groups, nodes, members):
    records = {}
    titles = {}
    for key, lines in groups:
        if not key.startswith("/RES"):
            continue
        headers = [i for i, row in enumerate(lines) if row.startswith("//(")]
        require(len(headers) == 2, f"Unexpected result header for {key}")
        ni, ui = headers
        require(lines[ni].startswith("//(N)/") and lines[ui].startswith("//(U)/"),
                f"Unexpected result columns in {key}")
        if key == "/RESLOADCASE/":
            require(ni == 2, "Invalid combination header")
            label = f"C{int(lines[0])}"
            titles[label] = lines[1]
        elif key in ("/RESLIVELOAD/", "/RESWINDLOAD/"):
            require(ni == 1, f"Missing group number in {key}")
            label = ("Q" if key == "/RESLIVELOAD/" else "W") + str(int(lines[0]))
        else:
            require(ni == 0, f"Unexpected group header in {key}")
            label = {"/RESSELFWEIGHT/": "SW", "/RESDEADLOAD/": "G_roof"}[key]
        require(label not in records, f"Duplicate MST result {label}")
        records[label] = {}
        for field, data, ids, width in (("n", lines[ni+1:ui], members, 2), ("u", lines[ui+1:], nodes, 4)):
            rows = tab(data, width)
            require(set(rows) == set(ids), f"Incomplete MST result {label}/{field}")
            value, step = map(np.stack, zip(*(display_numbers(rows[i]) for i in ids)))
            records[label][field] = (value.ravel(), step.ravel()) if field == "n" else (value, step)
    require(set(records) == set(BASIC) | set(titles), "Missing native result cases")
    return records, titles


def read_forces(native, fixture, op):
    expected = fixture["nodal_loads_mst_axes_kN"]
    observed = {"D": tab(native["/DEADLOAD/"], 4)}
    for block, group_map in GROUP_LOADS.items():
        rows = defaultdict(list)
        for line in native[block]:
            group, data = line.split(maxsplit=1)
            rows[int(group)].append(data)
        require(set(rows) == set(group_map), f"Missing native load group in {block}")
        observed.update({name: tab(rows[group], 4) for group, name in group_map.items()})
    source_order = ("D", "Lr", "S_half", *a3a.BASIS[2:6])
    vectors = np.zeros((len(op.xyz), 3, len(BASIC)))
    np.add.at(vectors[:, 2, 0], op.ends.ravel(), np.repeat(-0.5*G*op.mass, 2))
    force_errors = {}
    for j, name in enumerate(source_order, 1):
        source = {int(node): np.array(value) for node, value in expected[name].items()}
        echo = observed[name]
        require(echo.keys() == source.keys() and echo.keys() <= op.rows.keys(), f"Load coverage varies for {name}")
        peak_error = 0.0
        for node, xyz in source.items():
            value, steps = display_numbers(echo[node])
            check_displayed(xyz, value, steps, f"Native load {name}/{node}")
            peak_error = max(peak_error, float(np.max(abs(xyz-value))))
            vectors[op.rows[node], :, j] = 1000*flip_vector_axis(xyz, 0)
        force_errors[name] = peak_error
    return vectors.reshape(op.ndof, -1), force_errors


def match_grd(nodes, members, printed):
    tagged = read_grd_blocks(ROOT/"model.grd", len(nodes), len(members))
    require(len(tagged) == len(BASIC), "GRD basic-case count differs from MST text")
    match = {}
    for tag, (u, n, r) in tagged.items():
        candidates = []
        for case in BASIC:
            fields = printed[case]
            if all(np.all(abs(x-fields[k][0]) <= fields[k][1]/2 + 5e-6)
                   for k, x in (("u", u), ("n", n))):
                candidates.append(case)
        require(len(candidates) == 1 and candidates[0] not in match,
                f"Ambiguous GRD tag {tag}: {candidates}")
        match[candidates[0]] = (tag, flip_vector_axis(u, 1), n, -flip_vector_axis(r, 1))
    require(set(match) == set(BASIC), "GRD-to-text matching is incomplete")
    fields = {k: np.stack([match[name][j] for name in BASIC], axis=-1)
              for j, k in enumerate(("u","n","r"),1)}
    return fields, {str(match[name][0]):name for name in BASIC}


def reaction_check(high, cases, supports, op):
    native_names = {"静荷载":"G", **{f"活荷载{k}":f"Q{k}" for k in (1,2)},
                    **{f"风荷载{k}":f"W{k}" for k in range(1,5)}}
    single = set()
    envelope = set()
    maximum = 0.0
    basic_file = ROOT/"model单工况支反力.txt"
    for row in basic_file.read_text(encoding="gbk").splitlines()[1:]:
        if not row.strip():
            continue
        node, raw_label, *numbers = row.split()
        node = int(node)
        label = native_names[raw_label]
        require(node in supports and (node,label) not in single, f"Unexpected basic reaction {row}")
        single.add((node,label))
        j = [cases.index("SW"), cases.index("G_roof")] if label == "G" else [cases.index(label)]
        ref = high["r"][op.rows[node]][:,j].sum(axis=-1)
        value, step = display_numbers(numbers)
        echo = -flip_vector_axis(value, 0)
        check_displayed(ref, echo, step, row, margin=1e-5)
        maximum = max(maximum, float(np.max(abs(ref-echo))))
    require(single == {(n,k) for n in supports for k in native_names.values()},
            "Incomplete native basic support reactions")
    env_file = ROOT/"model组合工况支反力.txt"
    for row in env_file.read_text(encoding="gbk").splitlines()[1:]:
        if not row.strip():
            continue
        vals = row.split()
        node, label = int(vals[0]), f"C{int(vals[1])}"
        require(node in supports and label in cases[len(BASIC):], row)
        envelope.add((node,label))
        float_values, step = display_numbers(vals[-3:])
        check_displayed(high["r"][op.rows[node], :, cases.index(label)],
                        -flip_vector_axis(float_values, 0), step, row, margin=1e-5)
    return {"native_basic_rows":len(single),"native_basic_max_abs_kN":maximum,
            "native_envelope_distinct_support_case_pairs":len(envelope),
            "native_expected_combination_support_case_pairs":len(supports)*(len(cases)-len(BASIC)),
            "C7_envelope_support_count":sum(label=="C7" for _,label in envelope)}


def native_pair(model, op, basis, vectors, combos, nodes, members):
    record = {"model":model, "physics":{"combinations":combos}}
    sample = SimpleNamespace(folder=ROOT, record=record)
    _, _, load_error, coord_error = apdl_model_metadata(sample, op, basis, vectors, PAIR_CASE)
    (ROOT/"case07.inp").write_text(
        (INPUT/"02_l_saddle/case03.inp").read_text(encoding="ascii")
        .replace("combination 3","combination 7").replace("case03_", "case07_")
        .replace("ACEL,0,0,-12.74","ACEL,0,0,-9.8"), encoding="ascii"
    )
    require(read_gravity(ROOT/"case07.inp") == G, "Incorrect paired gravity")
    SCRATCH.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="preflight_", dir=SCRATCH))
    directory = scratch/"grid_625"/"combo"
    directory.mkdir(parents=True)
    for name in ("model.dat","case07.inp"):
        (directory/name).write_bytes((ROOT/name).read_bytes())
    with ascii_scratch(scratch) as alias:
        run = run_job(alias, directory, "case07.inp", "case07")
    output = apdl_output(directory, "case07", nodes, members)
    return output, {"job":run,"C7_nodal_force_export_max_N":load_error,
                    "maximum_native_coordinate_difference_m":coord_error}


def csv_outputs(high, cases, nodes, members, supports, op):
    for field, name, ids, columns in (
        ("u","displacements",nodes,("ux_mm","uy_mm","uz_mm")),
        ("n","member_forces",members,("axial_kN_tension_positive",)),
        ("r","support_reactions",supports,("rx_kN","ry_kN","rz_kN")),
    ):
        with (ROOT/f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["case_id","source","element_id" if field=="n" else "node_id",*columns])
            for j,case in enumerate(cases):
                kind = "MST_GRD" if j<len(BASIC) else "MST_GRD_LINEAR_COMBINATION"
                for k,eid in enumerate(ids):
                    row = op.rows[eid] if field=="r" else k
                    writer.writerow([case,kind,eid,*[f"{x:.16g}" for x in np.atleast_1d(high[field][row,...,j])]])


def write_a3a(model, basis, combo, op):
    # A3a stores SW + roof dead under D; keep the original SW model in provenance.
    combined = (basis[:,0]+basis[:,1],basis[:,2],*basis[:,4:].T,basis[:,3])
    def entry(case, vec, i):
        loads = a3a.aggregate_loads((node, dof, vec[3*row+j])
                                   for node,row in op.rows.items() for j,dof in enumerate(a3a.DOFS))
        return {"id":case,"includes_self_weight":i==0,"loads":loads}
    rows = [entry(name, vec, i) for i,(name,vec) in enumerate(zip(a3a.BASIS,combined,strict=True))]
    record = {
        "schema_version":a3a.VERSION,"case_id":"mst_grid_625_multiload_preflight",
        "units":a3a.SCHEMA["properties"]["units"]["const"],"split_role":"unassigned",
        "model":model,"mother_geometry_id":a3a.geometry_id(model),"load_basis_id":a3a.load_id(rows),
        "state":a3a.state_from([]),
        "physics":{"basis":rows,"combinations":[{"id":c["id"],"coefficients":c["coefficients"]} for c in combo],
                   "self_weight_mode":"explicit_nodal_in_D_only_no_solver_gravity"},
        "capability_profile":{"damage_mechanism":list(a3a.MECHANISMS),"quality_level":"probe_only"},
        "provenance":{"dataset_role":"synthetic export preflight","coordinate_system":"right handed, Z up",
                      "MST_snow_group":"live group 2","SW_source":"MST auto, other nodes; 9.8 checked by force balance"},
    }
    a3a.validate(record)
    payload = a3a.json_payload(record)
    require(json.loads(payload)==record, "A3a neutral serialization did not round trip")
    (ROOT/"neutral_a3a.json").write_text(payload, encoding="utf-8")


def main():
    fixture = json.loads((ROOT/"fixture.json").read_text(encoding="utf-8"))
    source = dict(blocks((ROOT/"input.log").read_text(encoding="ascii")))
    groups = blocks((ROOT/"model.log").read_text(encoding="gbk"))
    native = dict(groups)
    model, native_nodes, native_members, supports = build_model(ROOT, source, native)
    nodes = [x["id"] for x in model["nodes"]]
    members = [x["id"] for x in model["members"]]
    require(nodes == native_nodes and members == native_members, "GRD ordering has not been validated for this model")
    op = SparseTruss({"model":model,"state":a3a.state_from([])})
    printed,titles = text_results(groups,nodes,members)
    original = fixture["combinations"]
    require(titles == {x["id"]:x["title"] for x in original}, "Actual MST combination table differs")
    cases = [*BASIC, *(x["id"] for x in original)]
    basis, force_roundoff = read_forces(native, fixture, op)
    rows = [{"id": c["id"],"coefficients":[c["coefficients"][i] for i in (0,0,1,6,2,3,4,5)]}
            for c in original]
    C = np.array([r["coefficients"] for r in rows])
    values, tags = match_grd(nodes, members, printed)
    high = {key: np.concatenate([base,base @ C.T], axis=-1) for key,base in values.items()}
    force = np.column_stack([basis,basis @ C.T])
    py = sparse_results(op,force)
    stats = {}
    printed_stats = {}
    physical = {}
    pooled = {k:[] for k in high}
    for j, case in enumerate(cases):
        individual = {k:v[...,j] for k,v in high.items()}
        exact = {k:v[...,j] for k,v in py.items()}
        result = pair_results(individual,exact,op.fixed)
        stats[case]={k:item[0] for k,item in result.items()}
        for key, (_, delta) in result.items():
            pooled[key].extend(delta)
        physical[case]={"free_reaction":free_reaction_gate(op,force[:,j],individual["r"]),
                        "balance":balance(op,force[:,j],individual["r"])}
        printed_stats[case]={}
        for key in ("u","n"):
            observed,step=printed[case][key]
            if key=="u":
                observed=flip_vector_axis(observed,1)
            check_displayed(individual[key],observed,step,f"{case}/{key}",margin=1e-5)
            printed_stats[case][key]=dict(print_step_min=float(step.min()),print_step_max=float(step.max()),
                gate=compare(observed,exact[key],key)[0])
    reactions = reaction_check(high,cases,supports,op)
    apdl, paired = native_pair(model,op,basis,force[:,len(BASIC):], rows,nodes,members)
    ix=cases.index(PAIR_CASE)
    mst_c7={key:arr[...,ix] for key,arr in high.items()}
    py_c7={key:arr[...,ix] for key,arr in py.items()}
    apdl_results={
        "mst_vs_apdl":{k:v[0] for k,v in pair_results(mst_c7,apdl,op.fixed).items()},
        "apdl_vs_python":{k:v[0] for k,v in pair_results(apdl,py_c7,op.fixed).items()},
    }
    gate = (all(not s["violations"] for table in stats.values() for s in table.values())
            and all(not x["free_reaction"]["violations"] for x in physical.values())
            and all(not s["violations"] for table in apdl_results.values() for s in table.values()))
    direct_combo=original[6]["id"]
    meta = {
        "package_role":"synthetic_export_preflight",
        "model_version":"MST2025 (local Windows installation 2025.03)",
        "static_run_ui":"check without resizing",
        "use_standard_values_for_combination_displacement":False,
        "mst_native_nonlinear_switch_evidence":"Not separately captured; direct text and basic FE corroborate linearity for this run",
        "coordinate_system_native":"MST left handed +Z down",
        "coordinate_system_analysis":"right handed +Z up",
        "coordinates_m_force_kN_displacement_mm":True,
        "member_type":"pin-jointed circular Q235 axial bars, paired APDL LINK8",
        "support_type":"global fixed/released translations only",
        "node_type":NODE_TYPE,"auto_self_weight":True,"native_gravity_direction":"+Z",
        "native_gravity_resultant_kN":float(values["r"][:,2,0].sum()),
        "independent_bare_member_weight_kN":float(op.mass.sum()*G/1000),
        "verified_effective_gravity_m_s2":float(values["r"][:,2,0].sum()*1000/op.mass.sum()),
        "native_nodal_mass_rows":len(native["/NODEMASS/"]),
        "snow_mapping":"half-span downward snow as an independent equivalent nodal field in live-load group 2",
        "paired_case":direct_combo,"APDL_evidence":paired,"GRD_basic_tag_map":tags,
    }
    (ROOT/"export_meta.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    write_a3a(model,basis,original,op)
    csv_outputs(high,cases,nodes,members,supports,op)
    status = {
        "numerical_gate":gate,"node_count":len(nodes),"member_count":len(members),"support_count":len(supports),
        "basic_case_count":len(BASIC),"combination_count":len(original),"GRD_tag_to_case":tags,
        "nodal_external_load_print_max_error_kN":force_roundoff,
        "paired_case":direct_combo, "meta":meta,"native_reactions":reactions,
        "MST_GRD_and_reconstructed_vs_python":{k:{"maximum":max(v),"median":float(np.median(v))} for k,v in pooled.items()},
        "C7_APDL_pair_statistics": apdl_results,
        "combination_native_displacement_count":len(original)*len(nodes)*3,
        "combination_native_displacement_exceedances":sum(
            printed_stats[c["id"]]["u"]["gate"]["violations"] for c in original),
        "physical_by_case":physical,"statistics_by_case":stats,"printed_by_case":printed_stats,
        "evidence_sha256":{x.name:sha256(x.read_bytes()).hexdigest() for x in ROOT.iterdir()
                           if x.suffix in {".grd",".dat",".inp",".log",".txt"}},
    }
    (ROOT/"metrics.json").write_text(a3a.json_payload(status),encoding="utf-8")
    print(json.dumps({k:status[k] for k in ("numerical_gate","GRD_tag_to_case","native_reactions",
        "MST_GRD_and_reconstructed_vs_python","combination_native_displacement_exceedances")}))
    require(gate, "Preflight numerical gate failed; see metrics.json")


if __name__=="__main__":
    main()
