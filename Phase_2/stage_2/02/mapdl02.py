"""One isolated MAPDL 21.2 process per state. Re-reading a completed job never starts MAPDL."""
from batch02 import *
import subprocess, contextlib
from scipy.sparse.linalg import eigsh
from Phase_2.src.p2_apdl import apdl, runner, modal, records
import full02
CROSS=ROOT/"apdl"

def planned():
    roster=read("roster.json")
    items=[(t,"H") for t in roster["apdl"]]+[(roster["modal"],a) for a in "MAG"]
    # Deck adapter has nine healthy local names. Each run gets its own directory and a global id.
    slots=[*range(1,10),2,10,11,12]
    return [dict(run=f"job{i:02d}",tag=t,mode=a,slot=f"d{k:02d}",modal=t==roster["modal"])
            for i,((t,a),k) in enumerate(zip(items,slots),1)]

@contextlib.contextmanager
def ascii_dir(directory):
    need(directory.resolve().is_relative_to(CROSS.resolve()),"job_path")
    drive=next(chr(i)+":" for i in range(90,69,-1) if not runner._mapped(chr(i)+":"))
    subst=str(Path(os.environ["SystemRoot"])/"System32/subst.exe")
    def launch(arg):
        subprocess.run([subst,drive,arg],check=True,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    launch(str(directory.parent.resolve()))
    target=runner._mapped(drive)
    try:
        path=Path(drive+"/")/directory.name
        need(target and path.samefile(directory),"mapped_path")
        yield path
    finally:
        need(runner._mapped(drive)==target,"mapping_changed")
        launch("/D")

def run_job(folder,j,m,F,parts,n):
    job=j["slot"]
    if (folder/"launch.json").exists():
        out=read(folder/"launch.json")
        need(out.get("exit_code")==0 and out["job"]==j,"incomplete_process:"+j["run"])
        return out
    spec=apdl.write_job(folder,m,F,parts,n,job)
    cmd=[str(runner.EXE),"-b","-smp","-np","1","-j",job,"-i","input.dat","-o","solve.out"]
    with ascii_dir(folder) as cwd, (folder/"launcher.log").open("xb") as log:
        env=dict(os.environ,TMP=str(cwd),TEMP=str(cwd),ANSYS_LOCK="ON")
        launch=dict(job=j,command=cmd,work=str(cwd),deck_sha256=spec["deck_sha256"],
                   timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        save(folder/"launch.json",launch)
        start=time.perf_counter()
        proc=subprocess.Popen(cmd,cwd=str(cwd),env=env,stdout=log,stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW)
        watch=psutil.Process(proc.pid)
        peak=cpu=0.
        while proc.poll() is None:
            try:
                children=[watch]+watch.children(recursive=True)
                peak=max(peak,sum(c.memory_info().rss for c in children))
                cpu=max(cpu,sum(sum(c.cpu_times()[:2]) for c in children))
            except psutil.Error: pass
            time.sleep(.2)
        launch.update(exit_code=proc.returncode,seconds=time.perf_counter()-start,
                      peak_tree_MiB=peak/2**20,cpu_sample_s=cpu)
        save(folder/"launch.json",launch)
        need(proc.returncode==0,"MAPDL_exit:"+str(proc.returncode))
    return launch

def modes(m,j):
    ix=m["free"]
    k,mass=[m[q][ix][:,ix] for q in ("K","M")]
    size=16
    while True:
        w,u=eigsh(k,M=mass,k=size,sigma=0.,which="LM",tol=1.e-12,
                  v0=rng(2401,j["tag"],"modal",j["mode"]).normal(size=len(ix)))
        need(w.min()>0 and np.isfinite(w).all(),"modal_roots")
        f=np.sqrt(w)/(2*np.pi)
        try:
            select=modal._selection(f,len(ix))
            break
        except ValueError as e:
            if str(e)!="truncated_cluster" or size>=64:raise
            size*=2
    n=select["n_modes"]
    return f[:n],u[:,:n],select

def audit_modal(folder,j,m,ref):
    f,u,sel=ref
    free=m["free"]
    job="dm"+j["slot"][1:]
    mass=float(m["mass"].sum()+7.*len(m["xyz"]))
    k2,m2,eq,details=full02.mapped(folder/(job+".full"),m,expected_name=job,
        expected_mass=m["M"].toarray(),total_kg=mass,limit=1e-8)
    table(folder/"equation_map.csv",eq)
    k1,m1=[m[q][free][:,free].toarray() for q in ("K","M")]
    freq,v=apdl.read_modes(folder,m,len(f))
    need(np.max(abs(v[m["fixed"]]))<1e-12,"modal_boundary")
    py,x=modal._residual(k1,m1,f,u)
    ans,y=modal._residual(k2,m2,freq,v[free])
    cmp=modal._mode_comparison(m1,f,x,freq,y)
    info=dict(tag=j["tag"],mode=j["mode"],total_kg=mass,reference=py,actual=ans,
              selection=sel,comparison=cmp,source=details,K_rel=rel(k2,k1),M_rel=rel(m2,m1))
    info.update(passed=py["passed"] and ans["passed"] and cmp["passed"] and max(info["K_rel"],info["M_rel"])<=1e-8)
    save(folder/"modal.json",info)
    np.savez_compressed(folder/"modal.npz",Kff=k2,Mff=m2,free=free,f_Hz=freq,phi=y,
                        python_f_Hz=f,python_phi=x,python_Kff=k1,python_Mff=m1)
    need(info["passed"],"modal_check:"+j["run"])
    return info

def prepare(j,v):
    tag=j["tag"]
    r=geom(tag)
    need(v["seat"]["role"]=="dev" and v["apdl"] and sha(f"geometries/{tag}.json.gz")==v["sha256"],"cross_scope")
    bar=v["single"][2]
    args=() if j["mode"]=="H" else (j["mode"],bar["member_id"],bar["d"])
    m=fe.build(r,v["seat"],*args)
    parts=records.components(m)
    F=dict(m["forces"],C06=sum(parts.values())) if not args else {"C06":sum(parts.values()),"W+X":m["forces"]["W+X"]}
    return m,F,parts

def process(j,v):
    t=prof()
    folder=CROSS/j["run"]
    m,F,parts=prepare(j,v)
    ref=modes(m,j) if j["modal"] else None
    n=len(ref[0]) if ref else 0
    launch=run_job(folder,j,m,F,parts,n)
    out,audit=apdl.read_job(folder,m,F,parts,n,j["slot"])
    save(folder/"audit.json",audit)
    np.savez_compressed(folder/"responses.npz",**{a+"_"+b:z for a,row in out.items() for b,z in row.items()})
    if ref:
        st=prof()
        info=audit_modal(folder,j,m,ref)
        check_s=elapsed(st)["wall_s"]
    result=dict(**j,steps=len(F),bars=len(m["edges"]),member_id=m["member"],d=m["d"],modes=n,
                max_load_error=max(x["rel"] for x in audit["actual_loads"]),
                license_wait_s=audit["license_wait_s"],process_s=launch["seconds"],
                peak_tree_MiB=launch["peak_tree_MiB"],cpu_sample_s=launch["cpu_sample_s"],
                warnings=audit["warnings"],errors=audit["errors"],modal_check_s=check_s if ref else 0,
                response_sha=sha(folder/"responses.npz"),deck_sha=sha(folder/"input.dat"),log_sha=sha(folder/"solve.out"))
    if ref:result.update(K_rel=info["K_rel"],M_rel=info["M_rel"],max_mode_residual=info["actual"]["max_residual"])
    save(folder/"result.json",result)
    return result

def main():
    jobs=planned()
    data=models()
    lock("apdl/plan.json",dict(jobs=jobs,executable=runner.initialize(),draw_sha=sha("admitted.json")))
    rows=[]
    for j in jobs:
        print("MAPDL",j,flush=True)
        folder=CROSS/j["run"]
        try:
            if (folder/"result.json").exists():
                result=read(folder/"result.json")
                need(all(result[k]==v for k,v in j.items()) and all(result[k]==sha(folder/f) for k,f in
                    (("response_sha","responses.npz"),("log_sha","solve.out"),("deck_sha","input.dat"))),"cache")
            else:
                result=process(j,data[j["tag"]])
            rows.append(result)
            table("apdl/jobs.csv",rows)
            print(j["run"],result["process_s"],result.get("max_mode_residual"),flush=True)
        except Exception:
            save(folder/("error_"+str(time.time_ns())+".json"),dict(job=j,traceback=traceback.format_exc()))
            raise
if __name__=="__main__":main()
