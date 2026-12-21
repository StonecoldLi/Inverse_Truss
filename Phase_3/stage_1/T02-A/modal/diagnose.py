"""Post-check diagnostics only. Do not overwrite original predictions or tolerances."""
import csv, io, time, os, hashlib, datetime, json
from pathlib import Path
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
import threadpoolctl
from numpy.linalg import norm
D=Path(__file__).resolve().parent
ROOT=D.parents[3]
tic=time.perf_counter()
def stamp():return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")
def pools():
    np.eye(3)@np.eye(3)
    t=threadpoolctl.threadpool_info()
    assert t and all(x["num_threads"]==1 for x in t)
    return t
reads=[]
def get(path):
    b=path.read_bytes()
    reads.append((stamp(),path.relative_to(ROOT).as_posix(),hashlib.sha256(b).hexdigest()))
    return b
def rows(file):return list(csv.DictReader(get(D/file).decode("utf-8-sig").splitlines()))
begin=stamp()
before=pools()
get(D/"diagnose.py")
x=get(ROOT/"Phase_2/stage_2/05/nominal/dev_C2_S1_01.npz")
assert reads[-1][2]=="bc169eccb0970527ca28501efda3fce62f2ef9a9a53a9e434afc1b78ad71d672"
with np.load(io.BytesIO(x),allow_pickle=False) as z:
    xyz=z["xyz_m"];E=z["E_Pa"];A=z["area_m2"];ends=z["connectivity"]; ids=z["member_ids"].astype(str).tolist()
with np.load(io.BytesIO(get(D/"checks.npz")),allow_pickle=False) as z: a=dict(z)
free=a["free"]; Q=a["zrows"]; M=a["mass"]; K=a["K0"]
l=np.tile([1,-1,1],len(xyz))[free]
reflect=np.argmin(norm(xyz[:,None,:]*[1,-1,1]-xyz[None,:,:],axis=2),axis=1)
assert np.array_equal(reflect[reflect],np.arange(len(xyz)))
assert np.max(np.abs(xyz[reflect]-xyz*[1,-1,1]))<1.e-11
mirror={int(j):i for i,j in enumerate(free)}
p=np.array([mirror[3*reflect[j//3]+j%3] for j in free])
def sym(m):return norm(m[p][:,p]*l[:,None]*l[None,:]-m)/norm(m)
record=[];flags=rows("relative_flags.csv")
def check():
    for t in rows("derivatives.csv"):
        key=t["key"];member=t["member"]; r=ids.index(member); d=float(t["d"]);j=int(t["order"])-1
        prefix=key if d else "H"
        f=a[prefix+"_Hz"][j];phi=a[prefix+"_mass_normalized"][:,j]
        i0,i1=ends[r]
        branch=xyz[i1]-xyz[i0];length=norm(branch)
        b=np.zeros_like(xyz);b[i0]=-branch/length;b[i1]=branch/length;b=b.ravel()[free]
        Ke=E[r]*A[r]/length*np.outer(b,b)
        current=K-d*Ke
        lam=(2*np.pi*f)**2
        # Bordered direct solve, scaled constraint for conditioning.
        scale=1.e6; v=scale*M@phi
        H=np.block([[current-lam*M,v[:,None]],[v[None,:],np.zeros((1,1))]])
        Y=np.linalg.solve(H,np.r_[Ke@phi,0.])
        hz=-scale*Y[-1]/(8*np.pi**2*f)
        y=phi[Q]/norm(phi[Q]); tangent=(Y[Q]-y*(y@Y[Q]))/norm(phi[Q])
        ef=abs(hz-float(t["df_Hz"]))
        ev=norm(tangent-a[key+"_dy"][:,j])
        diff=norm(phi[p]*l+phi)/norm(phi)
        extension=abs(b@phi)
        marked=[x["test"] for x in flags if x["key"]==key+"/"+str(j+1)]
        anti=member=="102" and j in (2,3,4)
        iszero=anti and diff<1.e-9 and extension<1.e-12
        if anti:assert iszero and sym(current)<1.e-12
        assert ef<1.e-10 and ev<1.e-10
        if iszero:reason="antisymmetry"
        elif marked:
            assert marked==["df"] and t["proj_strict"]=="1" and t["dy_strict"]=="1"
            reason="raw_frequency_cancellation"
        else:reason="none"
        record.append((key,j+1,member,"|".join(marked),reason,diff,extension,ef,ev))
check()
assert len(record)==162
with (D/"diagnostic.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f);w.writerow("key order member flags diagnosis odd_shape_error abs_axial_extension abs_bordered_df_error abs_bordered_dy_error".split());w.writerows(record)
output=dict(begin=begin,end=stamp(),seconds=time.perf_counter()-tic,before=before,after=pools(),reads=reads,
        relative_reflection_errors=[sym(K),sym(M)],max_bordered_df=max(v[-2] for v in record),
        max_bordered_dy=max(v[-1] for v in record),antisymmetry=sum(v[4]=="antisymmetry" for v in record),
        direct_cancellation=sum(v[4]=="raw_frequency_cancellation" for v in record))
(D/"diagnostic.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
print(output)
