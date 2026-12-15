"""Run one MAPDL batch per mother geometry and archive strict USRP records."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from pilot_models import SEED, groups
from apdl import read_result, render_input
from physics import AxialFE, balance_errors, relative_error
from run_phase1 import DEFAULT_ANSYS, require_metrics, save_json
from usrp import decode_case, encode_case, verify_reference


def solvecase_audit(case, parsed):
    reference = AxialFE(case)
    freq = reference.modal()[0][:case.model.n_modes]
    discrepancies = {"frequency_relative_max": float(np.max(np.abs(parsed["frequencies"] / freq - 1)))}
    for load in case.model.loads:
        measured = parsed["static"][load.id]
        expected_u, expected_rf, expected_n = reference.static(load)
        force, moment = balance_errors(case.model, load, measured["reactions"], np.zeros_like(expected_u))
        discrepancies[load.id + "_displacement"] = relative_error(measured["displacements"], expected_u)
        discrepancies[load.id + "_reaction"] = relative_error(measured["reactions"], expected_rf)
        discrepancies[load.id + "_axial"] = relative_error(measured["element_forces"][:,0], expected_n)
        discrepancies[load.id + "_force_balance"] = force
        discrepancies[load.id + "_moment_balance"] = moment
    require_metrics(discrepancies, 1e-5, case.id)
    return discrepancies


def run_group(group, ansys, destination):
    final = destination / group.id
    if final.is_dir():
        summary = json.loads((final / "batch_summary.json").read_text(encoding="utf8"))
        if (summary["case_ids"] != [c.id for c in group.cases]
                or summary["geometry"] != group.geometry or summary["role"] != group.role
                or summary["subtype"] != group.subtype):
            raise ValueError(f"Existing batch does not match {group.id}")
        for case in group.cases:
            nominal = decode_case(encode_case(case))
            if (final / case.id / "solve.inp").read_text(encoding="ascii") != render_input(nominal):
                raise ValueError(f"Existing input differs for {case.id}. Use a new output directory.")
        return summary

    staged = destination / f"{group.id}.partial"
    staged.mkdir()
    began = perf_counter()
    with TemporaryDirectory(prefix="spatial_p2_") as tmp:
        scratch = Path(tmp)
        if not str(scratch).isascii():
            raise ValueError("MAPDL requires ASCII scratch")
        batch = []
        for raw in group.cases:
            case = decode_case(encode_case(raw))
            sub = scratch / case.id
            sub.mkdir()
            deck = render_input(case)
            (sub / "solve.inp").write_text(deck.rsplit("/EXIT,NOSAV", 1)[0], encoding="ascii")
            batch.extend([f"/CWD,'{sub.as_posix()}'", "/INPUT,solve,inp", "FINISH"])
            target = staged / case.id
            target.mkdir()
            (target / "solve.inp").write_text(deck, encoding="ascii")
        (scratch / "batch.inp").write_text("\n".join([*batch, "/EXIT,NOSAV"]) + "\n", encoding="ascii")
        try:
            job = subprocess.run(
                [str(ansys), "-b", "-smp", "-np", "1", "-j", group.id, "-i", "batch.inp", "-o", "batch.out"],
                cwd=scratch, capture_output=True, timeout=300, check=False)
            (staged / "launcher.log").write_bytes(job.stdout + job.stderr)
        finally:
            for name in ("batch.inp", "batch.out", f"{group.id}.err"):
                if (scratch / name).is_file():
                    shutil.copy2(scratch / name, staged / name)
        out = (staged / "batch.out").read_text(encoding="ascii", errors="replace")
        totals = {key.lower(): int(value) for key, value in re.findall(
            r"NUMBER OF (WARNING|ERROR)\s+MESSAGES ENCOUNTERED\s*=\s*(\d+)", out)}
        if job.returncode or totals.get("error", 1) or "ANSYS RUN COMPLETED" not in out:
            raise RuntimeError(f"MAPDL batch failed: {staged / 'batch.out'}")
        reference = None
        discrepancies = {}
        for case in group.cases:
            src = scratch / case.id
            parsed = read_result(case, src)
            parsed["solver_messages"] = totals
            discrepancies[case.id] = solvecase_audit(case, parsed)
            record = encode_case(case, parsed)
            record["audit_view"].update(
                purpose="phase2_pilot", subtype=group.subtype, group_role=group.role,
                batch_log="../batch.out", geometry=group.geometry,
                regions={str(member): region for member,region in group.regions.items()},
            )
            decode_case(record)
            if case.healthy_reference:
                verify_reference(record, reference)
            else:
                reference = record
            folder = staged / case.id
            for raw in src.glob("*.txt"):
                shutil.copy2(raw, folder / raw.name)
            save_json(folder / "usrp.json", record)
    summary = {
        "case_ids": [c.id for c in group.cases],
        "family": group.cases[0].model.family,
        "subtype": group.subtype, "role": group.role, "geometry": group.geometry,
        "static_solves": sum(len(case.model.loads) for case in group.cases),
        "modal_solves": len(group.cases), "warnings": totals.get("warning"),
        "errors": totals["error"], "elapsed_s": perf_counter() - began,
        "per_case_discrepancies": discrepancies,
    }
    save_json(staged / "batch_summary.json", summary)
    staged.rename(final)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ansys", type=Path, default=DEFAULT_ANSYS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.ansys = args.ansys.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    specs = list(groups())
    for group in specs:
        AxialFE(group.cases[0])
    plan = {
        "seed": SEED,
        "ansys_executable": str(args.ansys),
        "status": "running",
        "designed_groups": {g.id: {"subtype":g.subtype,"role":g.role,
                                  "case_ids":[c.id for c in g.cases]} for g in specs},
        "completed_batches": {},
    }
    save_json(args.output / "manifest.json", plan)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_group, group, args.ansys, args.output)
                       for group in specs]
            for group, future in zip(specs, futures):
                plan["completed_batches"][group.id] = future.result()
                save_json(args.output / "manifest.json", plan)
                print(f"Verified {group.id} ({len(group.cases)} states)", flush=True)
    except Exception as error:
        plan.update(status="failed", failure=str(error))
        raise
    else:
        plan["status"] = "passed"
    finally:
        save_json(args.output / "manifest.json", plan)


if __name__ == "__main__":
    main()
