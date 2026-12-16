"""Exercise real group, projection, geometry, mechanism and modal failure paths without solver jobs."""
from batch02 import *
from Phase_2.src.p2_geometry import pilot_kinematics as kin, geometry_checks as gc
from Phase_2.src.p2_schema import load_space
from Phase_2.src.p2_apdl import modal
from states02 import windcheck
from copy import deepcopy

def main():
    os.chdir(P.parent)  # read-only historical numbering fixture resolves from the project root
    checks=[]
    for lib in (dedup,load_space,gc,kin,fe,modal):
        for key,test in lib.fixture_cases().items():
            if key=="D-MOD-07": continue # pilot-only binary fixture; actual four .full jobs checked separately
            if isinstance(test,tuple):
                title,expected,run=test
                try: evidence=run()
                except ValueError as exc:
                    if str(exc)!=expected:raise
                    evidence=dict(actual=str(exc))
            else:
                evidence=test()
                expected=evidence["expected"]
            status=evidence.get("passed",evidence.get("status","pass")=="pass")
            actual=evidence["actual"]
            need(status and actual==expected,"fixture:"+key+":"+str(actual))
            checks.append(dict(id=key,expected=expected,actual=actual,passed=True,
                               **{k:evidence[k] for k in ("eta","eta_raw","ex_m","el") if k in evidence}))
    tag=read("roster.json")["apdl"][1]
    item=models()[tag]
    m=fe.build(geom(tag),item["seat"])
    wrong=deepcopy(m)
    wrong["forces"]["W-X"]=-m["forces"]["W+X"]
    try:windcheck(wrong)
    except ValueError as exc:
        need(str(exc)=="wind_partition","wrong_negative")
        checks.append(dict(id="opposite_wind",expected="wind_partition",actual=str(exc),passed=True))
    else: raise AssertionError("negated_wind_accepted")
    null=fe.support_probe(m)
    need(null["passed"],"support_algebra")
    save("support_algebra.json",null)
    tests=load_space.fixture_cases()
    save("projection_controls.json",{k:test() for k,test in tests.items()})
    save("closure_controls.json.gz",{k:dedup.fixture_cases()[k]() for k in ("DE-01","DE-02","DE-03","DE-04","DE-06")})
    table("controls.csv",checks)
    print(len(checks),"fixture checks + free and constrained null spaces")
if __name__=="__main__":main()
