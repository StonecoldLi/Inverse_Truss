"""Bounded MAPDL 21.2 execution. One exclusive directory per job; no process on import."""
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import subprocess
import time
import psutil

from .. import pilot as ctl
from ..p2_schema.budget_guard import logical_bytes,mapdl_timeout,BudgetError
from ..p2_schema.gate_guard import fingerprint,LIMITS
from .plan import require,dump

EXE=Path("D:/Program Files/ANSYS Inc/v212/ansys/bin/winx64/ANSYS212.exe")
EXE_SHA="6F208342CF6F183767C292FAE5E1E9C0254D0EE333E7517B139620B3D8B399AD"
MIB=1024**2


def initialize():
    require(fingerprint(EXE)["sha256"]==EXE_SHA,"MAPDL_executable_mismatch")
    return dict(path=str(EXE),sha256=EXE_SHA,required_release="2021 R2 Build 21.2",
                flags=["-b","-smp","-np","1"])


def _mapped(drive):
    buf=ctypes.create_unicode_buffer(32768)
    return buf.value if ctypes.windll.kernel32.QueryDosDeviceW(drive,buf,len(buf)) else ""


@contextmanager
def ascii_drive(root):
    ctl.check_path(root)
    require(root.name=="_ansys_tmp" and root.parent.parent==ctl.RUNS/"p2_2a","mapping_scope")
    letter=next(chr(i)+":" for i in range(90,69,-1) if not _mapped(chr(i)+":"))
    subst=str(Path(os.environ["SystemRoot"])/"System32/subst.exe")
    def command(arg):
        subprocess.run([subst,letter,arg],capture_output=True,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    command(str(root.resolve()))
    target=_mapped(letter)
    path=Path(letter+"/")
    try:
        require(target and path.samefile(root),"mapping_target")
        yield path,target
    finally:
        require(_mapped(letter)==target and path.samefile(root),"mapped_target_changed")
        command("/D")
        require(not _mapped(letter),"mapping_release")


def _stop(proc):
    descendants=[]
    try:
        descendants=psutil.Process(proc.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        pass
    for child in reversed(descendants):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=12)
    psutil.wait_procs(descendants,timeout=8)


class Meter:
    def __init__(self,run,budget,apdl_rows):
        self.run,self.budget,self.rows=run,budget,apdl_rows
        self.active=None
        self.cpu=0.
        self.number=0

    def begin(self,label,seconds=600,mb=256):
        require(self.active is None,"nested_cpu")
        budget=self.budget
        require(budget.spent()["cpu_s"]+seconds+1800<=LIMITS["cpu_s"],"downstream_cpu_reserve")
        self.active=self.run.name if not self.number else self.run.name+f"-cpu{self.number:02d}"
        self.number+=1
        self.limit=logical_bytes(ctl.RUNS)+mb*MIB
        self.seconds=seconds
        budget.reserve(self.active,{"cpu_s":seconds},(mb+24)*MIB)
        self.started=budget.start(self.active)
        self.label=label
        print("CPU",label,flush=True)

    def tick(self,detail):
        now=time.monotonic()-self.started
        size=logical_bytes(ctl.RUNS)
        self.budget.peak=max(size,self.budget.peak)
        if now>=self.seconds-10 or size>self.limit-4*MIB:
            raise BudgetError("cpu_segment_bound "+self.label)
        self.budget.add("heartbeat",run=self.active,stage=self.label,progress=str(detail),cpu_s=now)

    def end(self):
        if self.active:
            elapsed=time.monotonic()-self.started
            self.cpu+=elapsed
            name,self.active=self.active,None
            self.budget.settle(name,cpu_s=elapsed)

    def launch(self,directory,entry,scale,remaining):
        self.end()
        job=entry["job"]
        key=self.run.name+"-"+job
        b=self.budget
        spent=b.spent()
        timeout=mapdl_timeout(LIMITS["mapdl_s"]-spent["mapdl_s"],480 if scale=="S5" else 240)
        headroom=768 if scale=="S5" else 512
        threshold=logical_bytes(ctl.RUNS)+headroom*MIB
        require(directory.parent==self.run/"_ansys_tmp" and directory.name==job and
                (directory/"input.dat").is_file() and not (directory/"solve.out").exists(),"job_scope")
        initialize()
        b.reserve(key,dict(mapdl_starts=1,mapdl_s=timeout),(headroom+160)*MIB,
                  mapdl_core_reserve=remaining,scale=scale)
        pos=dict(run_id=self.run.name,job=job,seat_id=entry["seat_id"],mode=entry["mode"],scale=scale,
                 planned_steps=len(entry["load_ids"].split("|")),modal_requested=int(entry["modal"]),
                 load_steps=0,analysis_segments=0,mapdl_starts=0,retry=any(e.get("job")==job for e in self.rows),
                 event_id=None,timeout_s=timeout,elapsed_s=0.,license_wait_s=None,
                 peak_bytes=0,disk_peak_bytes=0,status="failed",directory=str(directory),exit_code=None)
        self.rows.append(pos)
        cmd=[str(EXE),"-b","-smp","-np","1","-j",job,"-i","input.dat","-o","solve.out"]
        start=None
        try:
            with ascii_drive(directory.parent) as (root,target):
                cwd=root/job
                env=dict(os.environ,TMP=str(cwd),TEMP=str(cwd),ANSYS_LOCK="ON")
                dump(directory/"launch.json",dict(real=str(directory),ascii=str(cwd),mapping=target,
                    command=cmd,tmp=str(cwd),status="exclusive",input_sha256=fingerprint(directory/"input.dat")["sha256"]))
                with (directory/"launcher.log").open("xb") as log:
                    start=b.start(key)
                    pos.update(mapdl_starts=1,event_id=b.events[-1]["seq"])
                    print("MAPDL",job,entry["seat_id"],entry["mode"],flush=True)
                    proc=subprocess.Popen(cmd,cwd=str(cwd),stdout=log,stderr=subprocess.STDOUT,env=env,
                                          creationflags=subprocess.CREATE_NO_WINDOW)
                    try:
                        watch=psutil.Process(proc.pid)
                        last=start
                        while proc.poll() is None:
                            now=time.monotonic()
                            size=logical_bytes(directory)
                            pos["disk_peak_bytes"]=max(size,pos["disk_peak_bytes"])
                            b.peak=max(b.peak,threshold-headroom*MIB+size)
                            if now-start>=timeout-4 or size>=(headroom-80)*MIB:
                                raise BudgetError("MAPDL_timeout_or_disk")
                            try:
                                rss=sum(child.memory_info().rss for child in [watch]+watch.children(recursive=True))
                                pos["peak_bytes"]=max(rss,pos["peak_bytes"])
                            except psutil.NoSuchProcess:
                                pass
                            if now-last>10:
                                b.add("heartbeat",run=key,stage=job,mapdl_s=now-start,disk_peak=pos["disk_peak_bytes"])
                                last=now
                            time.sleep(.08)
                    finally:
                        if proc.poll() is None:
                            _stop(proc)
                        pos["exit_code"]=proc.wait(timeout=8)
                        pos["elapsed_s"]=time.monotonic()-start
                    require(pos["exit_code"]==0,"MAPDL_exit_"+str(pos["exit_code"]))
                    pos["status"]="process_ok"
        finally:
            if start and not pos["elapsed_s"]:
                pos["elapsed_s"]=time.monotonic()-start
            b.settle(key,mapdl_starts=pos["mapdl_starts"],mapdl_s=pos["elapsed_s"])
            self.begin("check_"+job,seconds=420,mb=192)
            dump(directory/"process.json",pos)
        return pos
