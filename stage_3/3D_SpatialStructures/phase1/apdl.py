"""Generate standalone MAPDL inputs, run them in ASCII scratch, and parse raw tables."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

TRANSLATION = ("UX", "UY", "UZ")
ROTATION = ("ROTX", "ROTY", "ROTZ")
FORCE = ("FX", "FY", "FZ")
MOMENT = ("MX", "MY", "MZ")


def num(value):
    return format(float(value), ".17g")


def fixed_dof(restraint):
    axis = np.asarray(restraint.axis)
    index = int(np.argmax(np.abs(axis)))
    if not np.allclose(np.abs(axis), np.eye(3)[index], atol=1e-12, rtol=0):
        raise ValueError("Phase 1 MAPDL adapter supports Cartesian SPCs; general bases use the Python reference")
    return (TRANSLATION if restraint.quantity == "translation" else ROTATION)[index]


def model_commands(case):
    model = case.model
    lines = ["/PREP7", "ET,1,LINK180"]
    if model.beam_nodes:
        lines += ["ET,2,BEAM188", "KEYOPT,2,3,3"]
    for node_id, xyz in model.nodes.items():
        lines.append(f"N,{node_id}," + ",".join(map(num, xyz)))
    orientation_id = max(model.nodes) + 1
    materials = {}
    for section_id, element in enumerate(model.elements, 1):
        key = element.young, element.poisson, element.density
        if key not in materials:
            mid = materials[key] = len(materials) + 1
            for prop, value in zip(("EX", "PRXY", "DENS"), key):
                lines.append(f"MP,{prop},{mid},{num(value)}")
        area = element.current_area(case.area_losses)
        if element.beam:
            beam = element.beam
            lines.extend([
                f"SECTYPE,{section_id},BEAM,ASEC",
                "SECDATA," + ",".join(map(num, (area, beam.iy, 0, beam.iz, 0, beam.torsion, 0, 0, 0, 0))),
                f"SECCONTROL,{num(beam.shear_z)},,{num(beam.shear_y)}",
            ])
            orientation = np.add(model.nodes[element.nodes[0]], element.orientation)
            lines.append(f"N,{orientation_id}," + ",".join(map(num, orientation)))
            endpoints = (*element.nodes, orientation_id)
            orientation_id += 1
        else:
            lines.extend([f"SECTYPE,{section_id},LINK", f"SECDATA,{num(area)}"])
            endpoints = element.nodes
        lines.extend([f"TYPE,{2 if element.beam else 1}", f"MAT,{materials[key]}", f"SECNUM,{section_id}",
                      f"EN,{element.id}," + ",".join(map(str, endpoints))])
    for restraint in model.restraints:
        lines.append(f"D,{restraint.node},{fixed_dof(restraint)},0")
    lines.append("FINISH")
    return lines


def output_vector(name, nodes, item, components, constrained=None, mode=None):
    """ASCII result table. Limit APDL output lines to 128 characters."""
    columns = [f"out{i}" for i in range(1, len(components) + 1)]
    lines = [f"*CFOPEN,{name},txt" + (",,APPEND" if mode is not None else "")]
    if mode is not None:
        lines.append(f"mode_id={mode}")
    for node in nodes:
        lines.append(f"node_id={node}")
        for column, component in zip(columns, components):
            if constrained is not None and component not in constrained.get(node, set()):
                lines.append(f"{column}=0")
            else:
                lines.append(f"*GET,{column},NODE,{node},{item},{component}")
        keys = ["node_id"] if mode is None else ["mode_id", "node_id"]
        lines.append("*VWRITE," + ",".join(keys + columns))
        lines.append(f"({len(keys)}F9.0,{len(components)}E24.16)")
    lines.append("*CFCLOS")
    return lines


def output_elements(model, index):
    lines = ["ETABLE,axial,SMISC,1"]
    if model.beam_nodes:
        lines.extend(["ESEL,S,TYPE,,2", "ETABLE,beamy,SMISC,2", "ETABLE,beamz,SMISC,3",
                      "ETABLE,beamt,SMISC,4", "ALLSEL,ALL"])
    lines.append(f"*CFOPEN,element{index:02d},txt")
    for element in model.elements:
        lines.extend([
            f"elemid={element.id}", f"*GET,out1,ELEM,{element.id},ETAB,axial",
            f"*GET,out2,ELEM,{element.id},ETAB,beamy" if element.beam else "out2=0",
            f"*GET,out3,ELEM,{element.id},ETAB,beamz" if element.beam else "out3=0",
            f"*GET,out4,ELEM,{element.id},ETAB,beamt" if element.beam else "out4=0",
            "*VWRITE,elemid,out1,out2,out3,out4", "(F9.0,4E24.16)",
        ])
    lines.extend(["*CFCLOS", "ETABLE,ERAS"])
    return lines


def static_commands(model, case_load, index):
    lines = ["/SOLU", "ANTYPE,STATIC,NEW", "NLGEOM,OFF", "PSTRES,OFF", "FDELE,ALL,ALL", "OUTRES,ALL,ALL"]
    for action in case_load.actions:
        for value, label in zip((*action.force, *action.moment), (*FORCE, *MOMENT)):
            if value:
                lines.append(f"F,{action.node},{label},{num(value)}")
    lines.extend(["SOLVE", "FINISH", "/POST1", "SET,LAST", "RSYS,0"])
    lines.extend(output_vector(f"u{index:02d}", model.nodes, "U", ("X", "Y", "Z")))
    supports = {}
    for restraint in model.restraints:
        dof = fixed_dof(restraint)
        label = dict(zip((*TRANSLATION, *ROTATION), (*FORCE, *MOMENT)))[dof]
        supports.setdefault(restraint.node, set()).add(label)
    lines.extend(output_vector(f"rf{index:02d}", model.nodes, "RF", FORCE, supports))
    if model.beam_nodes:
        lines.extend(output_vector(f"rot{index:02d}", sorted(model.beam_nodes), "ROT", ("X", "Y", "Z")))
        lines.extend(output_vector(f"rm{index:02d}", sorted(model.beam_nodes), "RF", MOMENT, supports))
    lines.extend(output_elements(model, index))
    return lines + ["FINISH"]


def modal_commands(model):
    count = model.n_modes
    lines = ["/SOLU", "ANTYPE,MODAL,NEW", "FDELE,ALL,ALL", "PSTRES,OFF", "LUMPM,OFF",
             f"MODOPT,LANB,{count},,,,OFF", f"MXPAND,{count},,,YES", "SOLVE", "FINISH",
             "/POST1", "RSYS,0"]
    for mode in range(1, count + 1):
        lines.extend([f"SET,1,{mode}", f"mode_id={mode}", "*GET,modefreq,ACTIVE,0,SET,FREQ",
                      "*CFOPEN,frequencies,txt,,APPEND", "*VWRITE,mode_id,modefreq",
                      "(F9.0,E24.16)", "*CFCLOS"])
        lines.extend(output_vector("modes_u", model.nodes, "U", ("X", "Y", "Z"), mode=mode))
        if model.beam_nodes:
            lines.extend(output_vector("modes_rot", sorted(model.beam_nodes), "ROT", ("X", "Y", "Z"), mode=mode))
    return lines + ["FINISH", "/EXIT,NOSAV"]


def render_input(case):
    lines = [f"! Phase 1 spatial structures - {case.id}", "FINISH", "/CLEAR,NOSTART", *model_commands(case)]
    for index, load in enumerate(case.model.loads, 1):
        lines.extend(static_commands(case.model, load, index))
    lines.extend(modal_commands(case.model))
    return "\n".join(lines) + "\n"


def read_table(folder, file, keys, n_values):
    raw = np.loadtxt(folder / file, ndmin=2)
    key_array = np.asarray(keys)
    width = 1 if key_array.ndim == 1 else key_array.shape[1]
    if (raw.shape != (len(keys), width + n_values) or not np.isfinite(raw).all()
            or not np.array_equal(raw[:, :width], key_array.reshape(-1, width))):
        raise ValueError(f"Invalid data, key order or row count in {folder / file}")
    return raw[:, width:]


def read_result(case, folder):
    model = case.model
    nodes = list(model.nodes)
    beams = sorted(model.beam_nodes)
    rows = [element.id for element in model.elements]
    modes = list(range(1, model.n_modes + 1))
    responses = {}
    for index, load in enumerate(model.loads, 1):
        responses[load.id] = {
            "displacements": read_table(folder, f"u{index:02d}.txt", nodes, 3),
            "reactions": read_table(folder, f"rf{index:02d}.txt", nodes, 3),
            "element_forces": read_table(folder, f"element{index:02d}.txt", rows, 4),
        }
        if beams:
            responses[load.id]["rotations"] = read_table(folder, f"rot{index:02d}.txt", beams, 3)
            responses[load.id]["reaction_moments"] = read_table(folder, f"rm{index:02d}.txt", beams, 3)
    frequency = read_table(folder, "frequencies.txt", modes, 1).ravel()
    shape = read_table(folder, "modes_u.txt", [(mode, node) for mode in modes for node in nodes], 3)
    result = {"static": responses, "frequencies": frequency,
              "modes_u": shape.reshape(len(modes), len(nodes), 3)}
    if beams:
        rot = read_table(folder, "modes_rot.txt", [(mode, node) for mode in modes for node in beams], 3)
        result["modes_rot"] = rot.reshape(len(modes), len(beams), 3)
    return result


def collect_case(case, destination):
    output = (destination / "solve.out").read_text(encoding="ascii", errors="replace")
    totals = {key.lower(): int(value) for key, value in re.findall(
        r"NUMBER OF (WARNING|ERROR)\s+MESSAGES ENCOUNTERED\s*=\s*(\d+)", output)}
    if "ANSYS RUN COMPLETED" not in output or totals.get("error", 1):
        raise RuntimeError(f"MAPDL failed for {case.id}. Inspect {destination / 'solve.out'}")
    parsed = read_result(case, destination)
    parsed["solver_messages"] = totals
    return parsed


def run_case(case, ansys, destination, scratch_root=None, reuse_raw=False):
    deck = render_input(case)
    if reuse_raw and destination.is_dir():
        if (destination / "solve.inp").read_text(encoding="ascii") != deck:
            raise ValueError(f"Archived input differs for {case.id}. Use a new output directory.")
        return collect_case(case, destination)
    destination.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="apdl_spatial_", dir=scratch_root) as temporary:
        scratch = Path(temporary)
        if not str(scratch).isascii():
            raise ValueError("MAPDL requires an ASCII scratch path. Set --scratch to an ASCII directory.")
        (scratch / "solve.inp").write_text(deck, encoding="ascii")
        try:
            result = subprocess.run(
                [str(ansys), "-b", "-smp", "-np", "1", "-j", "spatial", "-i", "solve.inp", "-o", "solve.out"],
                cwd=scratch, capture_output=True, timeout=180, check=False,
            )
            (scratch / "launcher.log").write_bytes(result.stdout + result.stderr)
        finally:
            for file in scratch.iterdir():
                if file.is_file() and file.suffix in {".inp", ".txt", ".out", ".err", ".log"}:
                    shutil.copy2(file, destination / file.name)
        if result.returncode:
            raise RuntimeError(f"MAPDL failed for {case.id}. Inspect {destination / 'solve.out'}")
    return collect_case(case, destination)
