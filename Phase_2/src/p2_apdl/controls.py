"""Offline collection. No MAPDL or production model in any fixture."""
import os,subprocess,sys
from uuid import uuid4
import numpy as np
from ..p2_mechanics import sparse_fe,sensitivity,regression
from . import apdl,modal,plan,records
from ..p2_geometry.pilot_sampler import require
from ..p2_schema.gate_guard import fingerprint,GateError


def _scan(kind):
    from .anchor_audit import scan_fixture
    return scan_fixture(kind)


def _small():
    m=dict(node_ids=["1"],member_ids=["1"],free=np.array([0,1]),fixed=np.array([2]))
    rows=[]
    for k,v in (("large",1e8),("small",1e-2)):
        y=dict(u=np.array([v,0.,0.]),N=np.array([v]),R=np.array([0.,0.,v]))
        x=y|{"N":np.array([v+(1e-6 if k=="small" else 0)])}
        rows.extend(records.compare(m,x,y,"cross",k,1e-6))
    failed=[(r["load_id"],r["channel"]) for r in rows if not r["passed"]]
    return dict(actual="small_N" if failed==[("small","N")] else "wrong_outcome",rows=rows)


def _interrupt(tmp):
    child="""import os,sys
with open(sys.argv[1],'xb') as fp:
    fp.write(b'evidence')
    fp.flush()
    os.fsync(fp.fileno())
    if sys.argv[2]=='stop': os._exit(81)
    fp.write(b' complete')
"""
    a,b=(tmp/(uuid4().hex[:12]) for _ in range(2))
    a.mkdir()
    b.mkdir()
    def start(path,mode):
        return subprocess.run([sys.executable,"-B","-c",child,str(path/"fixture.bin"),mode],
                              capture_output=True,timeout=20).returncode
    old=start(a,"stop")
    bound=fingerprint(a/"fixture.bin")
    new=start(b,"finish")
    require(old==81 and new==0 and bound["bytes"]==8 and bound==fingerprint(a/"fixture.bin") and
            (b/"fixture.bin").read_bytes()==b"evidence complete","write_restart_failed")
    return dict(actual="new_id_original_preserved",before=bound,after=fingerprint(a/"fixture.bin"),
                old_id=a.name,new_id=b.name,exit_codes=[old,new],mapdl_starts=0)


def cases():
    from .anchor_audit import load_fixture
    blocks={"static":sparse_fe.fixture_cases(),"modal":modal.fixture_cases(),"apdl":apdl.fixture_cases(),
            "sensitivity":sensitivity.fixture_cases(),"regression":regression.fixture_cases(),
            "contract":{"D-INTERRUPT":("写入被中断后独立目录重跑","new_id_original_preserved",_interrupt),
                        "D-SMALL":("仅小载荷轴力通道超差","small_N",_small)}}
    for key,description,expected in (("hit","锚点与预抽杆重合","625"),("miss","独立锚点","626"),
               ("single","只有位移强","skip"),("equal","两个通道恰等底限","skip"),
               ("none","无双强时停机","no_dual_strong"),("mutant","首杆恒真变异","scan_order")):
        blocks["contract"]["D-ANCHOR-"+key.upper()]=(description,expected,lambda k=key:_scan(k))
    for key,description,expected in (("clean","斜面闭式积分核对两端","pass"),
             ("coefficient","两端共用错误恒载系数","D.roof_dead_surface_force"),
             ("normal","两端共同错配曲面法向","W+X.suction"),
             ("support","两端共同遗漏约束点活载","Lr.roof_live")):
        blocks["static"]["D-ANALYTIC-"+key.upper()]=(description,expected,lambda k=key:load_fixture(k))
    registry=[]
    functions={}
    for layer,items in blocks.items():
        for ident,(fixture,expected,fn) in items.items():
            require(ident not in functions and callable(fn) and expected and fixture,"registry_collision")
            functions[ident]=fn
            registry.append(dict(case_id=ident,layer=layer,cohort="D",fixture=fixture,expected=expected))
    return registry,functions
