"""MAPDL runtime evidence. Deck-listing lines cannot satisfy a solve gate."""
from pathlib import Path
import re

from .. import pilot as ctl
from ..p2_schema.gate_guard import fingerprint

HIST=ctl.ROOT/"Phase_1/probes"
A=HIST/"p1_a3a_multiload_schema/_ansys_tmp/grid_625/solve.out"
B=HIST/"p1_a3b_mst_reconcile/_ansys_tmp/preflight_6fh_adrw/grid_625/combo/solve.out"
SPLIT=re.compile(r"^[ \t]*\*+[ \t]+ANSYS SOLUTION ROUTINE[ \t]+\*+[ \t]*$",re.M)
SOLVE=re.compile(r"^[ \t]*\*+[ \t]+ANSYS SOLVE[ \t]+COMMAND[ \t]+\*+[ \t]*$",re.M)
DONE=re.compile(r"^[ \t]*\*+[ \t]+LOAD STEP +(\d+) +SUBSTEP +(\d+) +COMPLETED\.",re.M)
SET=re.compile(r"SET COMMAND GOT LOAD STEP= *(\d+) +SUBSTEP= *(\d+)")
ELEMENT=re.compile(r"^[ \t]*\d+ +(\d+) +(LINK180|LINK8|MASS21)\s+[\d.]",re.M)


def _require(ok,reason):
    if not ok:
        raise ValueError(reason)


def _read(filename):
    # Read only the solver execution section, not the potentially very large input echo.
    chunks=[]
    active=False
    with Path(filename).open("r",encoding="ascii",errors="replace") as f:
        for line in f:
            if re.match(r"^\s*\d+\s+",line) and not active:
                continue
            if SPLIT.match(line.rstrip()) or "ANSYS ANALYSIS DEFINITION (PREP7)" in line:
                active=True
            if active or re.search(r"\*+\s*(WARNING|ERROR|FATAL)\b|RELEASE=",line):
                chunks.append(line.upper())
    return "".join(chunks)


def _modal_setup(setup,modes,nn):
    """The frozen v212 /SOLU segment has a single effective setting of each kind.

    Validate every runtime line through SOLVE, including any later overrides.
    Do not infer settings from input echo, which is absent from this segment.
    """
    lines=[" ".join(s.split()) for s in setup.splitlines() if s.strip()]
    expected=[
        "PERFORM A MODAL ANALYSIS","THIS WILL BE A NEW ANALYSIS",
        f"DELETE ALL SPECIFIED NODAL LOADS FROM NODE 1 TO {nn} BY 1",
        "NUMBER OF NODAL LOADS DELETED= 0","DO NOT INCLUDE PRESTRESS EFFECTS",
        "USE DEFAULT MASS MATRIX FORMULATION","USE SYM. BLOCK LANCZOS MODE EXTRACTION METHOD",
        f"EXTRACT {modes} MODES","NORMALIZE THE MODE SHAPES TO THE MASS MATRIX",
        f"NUMBER OF MODES TO EXPAND= {modes}","CALCULATE ELEMENT RESULTS AND NODAL DOF SOLUTION",
        "PRINTOUT RESUMED BY /GOP"]
    _require(lines==expected,"apdl_modal_effective_settings")


def _parse(log,count,modes=0,expected=None,nn=None,ne=None,free=None,job=None):
    _require(log.count("ANSYS RUN COMPLETED")==1 and
             re.findall(r"RELEASE:\s*(\S+ \S+)\s+BUILD:\s*(\S+)",log)==[("2021 R2","21.2")],
             "apdl_banner")
    _require(not re.search(r"\*\*\*\s*(?:WARNING|ERROR|FATAL)\s*\*\*\*",log) and
             re.findall(r"NUMBER OF (WARNING|ERROR)\s+MESSAGES ENCOUNTERED\s*=\s*(\d+)",log)==
             [("WARNING","0"),("ERROR","0")],"apdl_message_count")
    _require(re.search(r"TOTAL NUMBER OF CORES REQUESTED +: +1 +\(SHARED MEMORY PARALLEL\)",log)
             and re.search(r"NUMBER OF THREADS PER PROCESS REQUESTED +: +1\b",log),"apdl_parallel_mode")
    license_s=re.findall(r"ELAPSED TIME SPENT OBTAINING A LICENSE\s*:\s*([0-9.]+) SECONDS",log)
    _require(len(license_s)==1,"apdl_license_evidence")
    sections=SPLIT.split(log)[1:]
    _require(len(sections)==len(SOLVE.findall(log))==count+int(modes>0),"apdl_segment_count")
    rows=[]
    for index,segment in enumerate(sections):
        modal=index>=count
        pair=SOLVE.split(segment)
        _require(len(pair)==2,"apdl_solve_count")
        setup,solved=pair
        _require(not re.search(r"^\s*(?:PERFORM A (?:TRANSIENT|HARMONIC)|LARGE DEFORMATION ANALYSIS|"
                               r"INCLUDE PRESTRESS EFFECTS|LARGE DEFLECTION EFFECTS|"
                               r"(?:NLGEOM|PSTRES),ON|EQSLV,(?!SPARSE)|ANTYPE,(?:TRANS|BUCKLE|HARMIC))",
                               setup,re.M),"apdl_setting_override")
        analysis=re.findall(r"^\s*ANALYSIS TYPE[ .]+(\w+)",solved,re.M)
        _require(analysis in ([],["MODAL" if modal else "STATIC"]),"apdl_effective_analysis")
        _require("FINISH SOLUTION PROCESSING" in solved and "ANSYS RESULTS INTERPRETATION (POST1)" in solved
                 and "WRITTEN ON RESULTS FILE:" in solved,"apdl_segment_completion")
        labels=SET.findall(solved)
        sizes=ELEMENT.findall(solved)
        actual_mass=sorted(set(int(n) for n,t in sizes if t=="MASS21"))
        actual_rods=sorted(set(int(n) for n,t in sizes if t=="LINK180" or (t=="LINK8" and expected is None)))
        if expected is not None:
            _require(analysis and "DO NOT INCLUDE PRESTRESS EFFECTS" in setup
                     and "DELETE ALL SPECIFIED NODAL LOADS" in setup,"apdl_effective_settings")
            _require(actual_mass==[nn] and actual_rods==[ne],"apdl_active_element_counts")
            _require(not re.search(r"^\s*ACEL(?:[ =]|$)",segment,re.M),"apdl_unexpected_gravity")
        identity=None
        if modal:
            _modal_setup(setup,modes,nn)
            _require(re.findall(r"^\s*CURRENT JOBNAME REDEFINED AS +(\w+)",log,re.M)[-1:]==["DM"+job[1:]]
                     and re.findall(r"^\s*DMODAL +(\w+)",log,re.M)==[job.upper()]
                     and re.findall(r"^\s*DMODEND +(\w+)",solved,re.M)==[job.upper()]
                     and re.findall(r"WRITTEN ON (?:ASSEMBLED MATRIX|MODAL MATRIX|RESULTS) FILE:\s*(\S+)",solved)
                     ==["DM"+job[1:]+suffix for suffix in (".FULL",".MODE",".RST")],"apdl_modal_job")
            _require("USE DEFAULT MASS MATRIX FORMULATION" in setup and
                     "NORMALIZE THE MODE SHAPES TO THE MASS MATRIX" in setup and
                     "BLOCK LANCZOS" in setup and "FREQUENCIES FROM BLOCK LANCZOS ITERATION" in solved
                     and "WRITTEN ON MODAL MATRIX FILE:" in solved and
                     re.search(rf"WRITTEN ON ASSEMBLED MATRIX FILE:\s*DM{job[1:]}\.FULL\b",solved),
                     "apdl_modal_evidence")
            _require(labels==[("1",str(i)) for i in range(1,modes+1)],"apdl_mode_indices")
            _require("DMODEND "+job.upper() in solved,"apdl_modal_end")
        else:
            # Legacy /NOPR logs do not print SOLUTION OPTIONS. The directly
            # observed sparse factorization, physical element work, single
            # converged static substep and result record must all be present.
            _require("SPARSE MATRIX DIRECT SOLVER." in solved and
                     "SPARSE SOLVER MINIMUM PIVOT" in solved and
                     "ELEMENT RESULT CALCULATION TIMES" in solved and
                     "NODAL LOAD CALCULATION TIMES" in solved and actual_rods and
                     DONE.findall(solved)==[("1","1")] and
                     "WRITTEN ON ASSEMBLED MATRIX FILE:" in solved and "NEW TRIANG MATRIX" in solved,
                     "apdl_static_evidence")
            if expected is not None:
                _require("SMALL DEFORMATION ANALYSIS" in setup and "PERFORM A STATIC ANALYSIS" in setup,
                         "apdl_small_deflection")
                _require(labels==[("1","1")] and re.search(rf"NUMBER OF EQUATIONS =\s*{free}\b",solved),
                         "apdl_static_index")
                marker=re.findall(r"DSTATEND +(\w+) +([HMAG]) +(\d+) +([A-Z0-9_+\-]+)",solved)
                _require(len(marker)==1 and " ".join(marker[0])==expected[index]["identity"].upper(),
                         "apdl_static_end")
                identity=marker[0][0].lower()+" "+" ".join(marker[0][1:])
        rows.append(dict(order=index+1,kind="MODAL" if modal else "STATIC",sets=labels,identity=identity,
                         active_type=analysis or ["inferred_static_from_runtime_record"],
                         sparse_or_lanczos=True,link_counts=actual_rods,mass_counts=actual_mass,
                         small_deformation="SMALL DEFORMATION ANALYSIS" in setup,
                         no_prestress="DO NOT INCLUDE PRESTRESS EFFECTS" in setup,completed=True))
    return dict(release="2021 R2",build="21.2",normal_completion=True,warnings=0,errors=0,
                license_wait_s=float(license_s[0]),segments=rows,static_count=count,n_modes=modes)


def check_log(folder,spec,model):
    path=Path(folder)/"solve.out"
    return _parse(_read(path),len(spec["static"]),spec["n_modes"],spec["static"],len(model["node_ids"]),
                  len(model["member_ids"]),len(model["free"]),spec["job"]) | {"log":fingerprint(path)}


def _fixture(code):
    root=B if code=="B" else A
    text=_read(root)
    if code=="echo":
        text=text.replace("SPARSE MATRIX DIRECT SOLVER."," 999 EQSLV,SPARSE",1)
    if code=="override":
        text=SOLVE.sub(" INCLUDE PRESTRESS EFFECTS\n"+r"\g<0>",text,count=1)
    if code=="partial":
        text=DONE.sub("",text,count=1)
    if code=="missing":
        text=SPLIT.sub("",text,count=1)
    result=dict(source=root.relative_to(ctl.ROOT).as_posix(),fingerprint=fingerprint(root),in_memory=True)
    try:
        result["evidence"]=_parse(text,1 if root==B else 8)
    except ValueError as err:
        return result|dict(actual=str(err))
    return result|dict(actual="accept")


def fixture_logs():
    cases=[("A","A3a 隐去回显的八段日志","accept"),("B","A3b 单段历史日志","accept"),
           ("echo","仅有稀疏命令回显","apdl_static_evidence"),
           ("override","命令后覆盖生效设置","apdl_setting_override"),
           ("partial","前段完成证据缺失","apdl_static_evidence"),
           ("missing","前段整段缺件","apdl_segment_count")]
    return {"D-LOG-"+name.upper():(desc,expected,lambda name=name:_fixture(name))
            for name,desc,expected in cases}
