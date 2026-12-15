"""D modal gate. Endpoint, mass, matrix, mode-shape and same-state witnesses (work order §4.4)."""
import hashlib
import io
import math
from pathlib import Path
import re

import numpy as np
from scipy import linalg

from .. import pilot as ctl
from ..p2_schema.gate_guard import fingerprint
from .modal_full import mapped, read_full


GAP = 1.e-3
MATRIX_LIMIT = 1.e-8
LEGACY = ctl.ROOT/"Phase_1/probes/p1_a3a_multiload_schema"
LEGACY_FULL = LEGACY/"_ansys_tmp/grid_625/a3a.full"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _ff(model,key):
    f = np.asarray(model["free"],dtype=int)
    return model[key].tocsr()[f][:,f].toarray()


def _digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def _error(a,b,denominator=None):
    a,b = np.asarray(a),np.asarray(b)
    _require(a.shape==b.shape and a.size and np.isfinite(a).all() and np.isfinite(b).all(),"matrix_shape")
    den = float(np.linalg.norm(b if denominator is None else denominator))
    _require(den>0,"matrix_empty")
    delta = np.abs(a-b)
    row,col = np.unravel_index(delta.argmax(),delta.shape)
    value = float(np.linalg.norm(delta)/den)
    return dict(relative=value,limit=MATRIX_LIMIT,passed=bool(value<=MATRIX_LIMIT),denominator=den,
                largest_abs=float(delta[row,col]),worst_index_0based=[int(row),int(col)])


def _bar_mass(mass):
    block = np.eye(3)*(mass/6)
    return np.block([[2*block,block],[block,2*block]])


def _indices(e):
    return np.concatenate([np.arange(3)+3*int(i) for i in e])


def _mass(model):
    """Independent per-component reconstruction, retaining the fixed DOFs."""
    edges = model["edges"]
    xyz = np.asarray(model["xyz"])
    mass = model["M"].toarray()
    n = len(xyz)
    expected = np.eye(n*3)*7.0
    lengths = np.linalg.norm(xyz[edges[:,1]]-xyz[edges[:,0]],axis=1)
    masses = lengths * model["rho"] * model["A"]
    _require(mass.shape==expected.shape and np.all(masses>0),"mass_dimension")
    for e,m in zip(edges,masses,strict=True):
        idx = _indices(e)
        expected[np.ix_(idx,idx)] += _bar_mass(m)
    total = float(math.fsum(masses)+7*n)
    rigid = np.tile(np.eye(3),(n,1))
    q = rigid.T@mass@rigid
    free = np.asarray(model["free"])
    ff = np.ix_(free,free)
    checks = dict(rigid_translation=_error(q,np.eye(3)*total),full=_error(mass,expected),
                  free=_error(mass[ff],expected[ff]))
    return dict(passed=all(v["passed"] for v in checks.values()),physical_kg=total,
                rod_kg=float(math.fsum(masses)),ball_kg=n*5,extra_kg=n*2,
                rigid_quadratic_kg=np.diag(q).tolist(),checks=checks)


def _selection(freq,dimension):
    """Return contiguous clusters through the eighth mode and one gap witness."""
    freq = np.asarray(freq)
    _require(freq.ndim==1 and 8 <= len(freq) <= dimension and np.isfinite(freq).all()
             and np.all(freq>0) and np.all(np.diff(freq)>=0),"nonpositive_or_unsorted_frequency")
    gaps = np.diff(freq)/freq[:-1]
    clusters = []
    i=0
    for j in range(1,len(freq)+1):
        if j==len(freq) or gaps[j-1]>=GAP:
            clusters.append([i+1,j])
            if j>=8:
                _require(j<len(freq) or j==dimension,"truncated_cluster")
                return dict(clusters=clusters,n_primary=j,n_modes=min(j+1,dimension),
                            gap_after=float(gaps[j-1]) if j<len(freq) else None,
                            spectrum_tail=bool(j==dimension))
            i=j
    raise ValueError("cluster_not_found")


def _residual(k,m,frequencies,shapes):
    """Check eigenpairs against their own K, M. No deflation or root replacement."""
    q = np.asarray(shapes,dtype=float)
    freq = np.asarray(frequencies,dtype=float)
    _require(q.shape==(len(k),len(freq)) and np.isfinite(q).all() and np.isfinite(freq).all(),
             "modal_shape_dimension")
    modal_mass = np.einsum("ij,ij->j",q,m@q)
    _require(np.all(modal_mass>0),"nonpositive_mode_mass")
    raw_error = float(np.max(np.abs(q.T@m@q-np.eye(len(freq)))))
    _require(raw_error<=1e-8,"raw_mass_orthogonality")
    q = q/np.sqrt(modal_mass)
    gram = q.T@m@q
    orth = float(np.max(np.abs(gram-np.eye(len(freq)))))
    ev = (2*np.pi*freq)**2
    lhs,rhs = k@q,(m@q)*ev
    den = np.maximum(np.linalg.norm(lhs,axis=0)+np.linalg.norm(rhs,axis=0),1e-30)
    residuals = np.linalg.norm(lhs-rhs,axis=0)/den
    maximum = float(np.max(residuals))
    data = dict(passed=bool(maximum<=1e-6 and orth<=1e-8 and np.all(freq>0)),frequencies_Hz=freq.tolist(),
                mass_diagonal_before_normalization=modal_mass.tolist(),mass_orthogonality_error=orth,
                raw_mass_orthogonality_error=raw_error,
                negative_root_ids=(np.flatnonzero(freq<0)+1).tolist(),zero_root_ids=(np.flatnonzero(freq==0)+1).tolist(),
                residuals=residuals.tolist(),denominators=den.tolist(),max_residual=maximum,
                worst_mode=int(np.argmax(residuals)+1))
    return data,q


def _mode_comparison(m, f1, p1, f2, p2):
    """The common metric is always the Python mass of the state under test."""
    f1,f2 = np.asarray(f1),np.asarray(f2)
    _require(len(f1)==len(f2),"mode_count")
    c1,c2 = _selection(f1,len(m)),_selection(f2,len(m))
    _require(c1["n_modes"]==len(f1) and c2["n_modes"]==len(f2) and c1["clusters"]==c2["clusters"],
             "cluster_partition")
    deviations = np.abs(f1-f2)/f1
    transform = linalg.cholesky(m,lower=False)
    shapes = []
    for start,end in c1["clusters"]:
        section = slice(start-1,end)
        a,b = transform@p1[:,section],transform@p2[:,section]
        if start==end:
            mac = float((a.T@b).item()**2 / ((a.T@a).item()*(b.T@b).item()))
            shapes.append(dict(first=start,last=end,mass_mac=mac,passed=mac>=.99))
        else:
            left = linalg.qr(a,mode="economic")[0]
            right = linalg.qr(b,mode="economic")[0]
            singular = linalg.svdvals(left.T@right)
            angles = np.arccos(np.clip(singular,0,1))
            largest = float(np.max(angles))
            shapes.append(dict(first=start,last=end,singular_values=singular.tolist(),
                               principal_angles_rad=angles.tolist(),max_angle_rad=largest,passed=largest<=1e-3))
    frequency_ok = bool(np.max(deviations)<=1e-5)
    return dict(passed=frequency_ok and all(r["passed"] for r in shapes),frequency_pass=frequency_ok,
                relative_frequency_errors=deviations.tolist(),max_frequency_error=float(np.max(deviations)),
                reference_selection=c1,other_selection=c2,shapes=shapes)


def reference(model):
    """Full dense generalized eigensolution on seat_00 only, before launch."""
    k,m = _ff(model,"K"),_ff(model,"M")
    _require(k.shape==m.shape==(282,282),"modal_scope_seat00")
    mass = _mass(model)
    _require(mass["passed"],"modal_mass_form")
    sym_k = float(np.linalg.norm(k-k.T)/np.linalg.norm(k))
    sym_m = float(np.linalg.norm(m-m.T)/np.linalg.norm(m))
    _require(max(sym_k,sym_m)<=1e-12,"modal_symmetry")
    # §4.2 stiffness screen remains distinct from the generalized eigenproblem.
    linalg.cholesky(k)
    roots = np.linalg.eigvalsh(k)
    _require(roots[0]>1e-10*roots[-1],"modal_near_zero_stiffness")
    _require(roots[-1]/roots[0]<=1e8,"modal_requires_spectrum_review")
    vals,vecs = linalg.eigh(k,m,driver="gvd")
    _require(np.isfinite(vals).all() and np.all(vals>0),"modal_nonpositive_root")
    freq = np.sqrt(vals)/(2*np.pi)
    select = _selection(freq,len(k))
    n = select["n_modes"]
    checks,vectors = _residual(k,m,freq[:n],vecs[:,:n])
    _require(checks["passed"],"python_modal_residual")
    return dict(passed=True,mode=model["mode"],member=model["member"],mass=mass,
                Kff_SHA256=_digest(k),Mff_SHA256=_digest(m),K_symmetry=sym_k,M_symmetry=sym_m,
                stiffness_min_over_max=float(roots[0]/roots[-1]),near_zero_stiffness_roots=0,
                all_eigenvalues_rad2_s2=vals.tolist(),frequencies_Hz=freq[:n].tolist(),
                vectors=vectors.tolist(),checks=checks,**select)


def _text(path, columns):
    with path.open("r",encoding="ascii") as handle:
        for line in handle:
            if not line.strip():
                continue
            parts = line.strip().replace(","," ").replace("D","E").replace("d","e").split()
            _require(len(parts)==columns,"modal_text_columns")
            data = tuple(map(float,parts))
            _require(all(math.isfinite(v) for v in data),"nonfinite_modal_output")
            yield data


def _read_modes(root, model, n):
    idx={int(id_):i for i,id_ in enumerate(model["node_ids"])}
    freq=np.full(n,np.nan)
    modes=np.full((len(idx),3,n),np.nan)
    for num,hz in _text(root/"frequencies.txt",2):
        _require(num.is_integer() and 1<=num<=n and np.isnan(freq[int(num)-1]),"frequency_id")
        freq[int(num)-1]=hz
    for num,node,x,y,z in _text(root/"modes_u.txt",5):
        _require(num.is_integer() and 1<=num<=n and node in idx,"modal_output_id")
        block=modes[idx[node],:,int(num)-1]
        _require(np.isnan(block).all(),"duplicated_node_mode")
        block[:]=x,y,z
    _require(np.isfinite(modes).all() and np.isfinite(freq).all(),"missing_node_mode")
    return freq,modes.reshape(len(idx)*3,n)


def _save(path,**arrays):
    stream=io.BytesIO()
    np.savez_compressed(stream,**arrays)
    ctl.write(path,stream.getvalue())


def audit(directory,model,ref,job):
    """Read same-process matrices and actual POST1 output. Preserve failures and old files."""
    directory=Path(directory).resolve()
    evidence=directory/"modal_evidence"
    _require(re.fullmatch(r"d\d{2}",job) and ref["mode"]==model["mode"] and ref["member"]==model["member"],
             "modal_job_binding")
    full=directory/f"dm{job[1:]}.full"
    summary=dict(job=job,directory=str(directory),mode=model["mode"],member=model["member"],
                 passed=False,errors=[],n_modes=ref["n_modes"],full_name=full.name)
    ctl.dumped(evidence/"reference.json",ref)
    try:
        reference_k,reference_m = _ff(model,"K"),_ff(model,"M")
        _require(ref["passed"] and _digest(reference_k)==ref["Kff_SHA256"] and
                 _digest(reference_m)==ref["Mff_SHA256"],"modal_reference_identity")
        k,m,mapping,header=mapped(full,model,expected_name=f"dm{job[1:]}",
                                  expected_mass=model["M"].toarray(),total_kg=ref["mass"]["physical_kg"],
                                  limit=MATRIX_LIMIT)
        ctl.table(evidence/"equation_map.csv",mapping)
        summary.update(header=header,K=_error(k,reference_k),M=_error(m,reference_m))
        _save(evidence/"effective.npz",Kff_N_m=k,Mff_kg=m,python_Kff_N_m=reference_k,
              python_Mff_kg=reference_m,free=model["free"])
        for key in ("K","M"):
            if not summary[key]["passed"]:
                summary["errors"].append(key+"_ff_mismatch")
        hz,modes=_read_modes(directory,model,ref["n_modes"])
        fixed=float(np.linalg.norm(modes[model["fixed"]]))
        _save(evidence/"output.npz",frequencies_Hz=hz,raw_xyz=modes,free=model["free"])
        summary.update(fixed_norm=fixed,frequencies_Hz=hz.tolist(),negative_roots=int(np.sum(hz<0)),
                       zero_roots=int(np.sum(hz==0)))
        _require(fixed<=1.e-10,"fixed_modal_output")
        _require(np.all(hz>0),"apdl_nonpositive_root")
        linalg.cholesky(k)
        ev=np.linalg.eigvalsh(k)
        summary.update(stiffness_min_over_max=float(ev[0]/ev[-1]),
                       near_zero_stiffness_roots=int(np.sum(ev<=1.e-10*ev[-1])))
        _require(ev[0]>1e-10*ev[-1],"apdl_near_zero_stiffness")
        checked,q=_residual(k,m,hz,modes[model["free"]])
        summary["apdl_modes"]=checked
        if not checked["passed"]:
            summary["errors"].append("apdl_modal_residual_or_mass_orthogonality")
        comparison=_mode_comparison(reference_m,ref["frequencies_Hz"],np.asarray(ref["vectors"]),hz,q)
        summary["cross"]=comparison
        if not comparison["passed"]:
            summary["errors"].append("modal_frequency_or_shape")
        _save(evidence/"normalized.npz",python_f=np.asarray(ref["frequencies_Hz"]),python_q=np.asarray(ref["vectors"]),
              apdl_f=hz,apdl_q=q)
        summary.update(passed=not summary["errors"],max_residual=max(checked["max_residual"],ref["checks"]["max_residual"]),
                       max_frequency_error=comparison["max_frequency_error"],
                       max_orthogonality_error=max(checked["mass_orthogonality_error"],ref["checks"]["mass_orthogonality_error"]))
    except Exception as error:
        import traceback
        summary["errors"].append(str(error))
        ctl.write(evidence/"exception.log",traceback.format_exc())
    ctl.dumped(evidence/"audit.json",summary)
    return summary


def compare_states(models,audits):
    """Check all three matrix differences against an independent single local bar."""
    _require(set(models)==set(audits)==set("HMAG"),"missing_modal_state")
    base=models["H"]
    anchor=models["M"]["member"]
    index=list(base["member_ids"]).index(anchor)
    edge=base["edges"][index]
    xyz=np.asarray(base["xyz"])
    dx=xyz[edge[1]]-xyz[edge[0]]
    length=float(np.linalg.norm(dx))
    b=np.concatenate((-dx,dx))/length
    dk=np.zeros((xyz.size,xyz.size))
    dm=np.zeros_like(dk)
    dofs=_indices(edge)
    dk[np.ix_(dofs,dofs)]=-.25*base["E"][index]*base["A"][index]/length*np.outer(b,b)
    dm[np.ix_(dofs,dofs)]=-.25*_bar_mass(base["rho"][index]*base["A"][index]*length)
    take=np.ix_(base["free"],base["free"])
    health={"K":_ff(base,"K"),"M":_ff(base,"M")}
    matrices={}
    normalized={}
    for state in "HMAG":
        model=models[state]
        audit_ = audits[state]
        _require(audit_["passed"] and state==model["mode"]==audit_["mode"] and
                 audit_["member"]==model["member"]==(None if state=="H" else anchor) and
                 np.array_equal(model["free"],base["free"]) and
                 np.array_equal(model["node_ids"],base["node_ids"]) and
                 np.array_equal(model["member_ids"],base["member_ids"]),"modal_state_binding")
        directory=Path(audit_["directory"])/"modal_evidence"
        with np.load(directory/"effective.npz",allow_pickle=False) as data:
            _require(np.array_equal(data["free"],base["free"]),"modal_free_order")
            matrices[state]={"K":data["Kff_N_m"],"M":data["Mff_kg"]}
        if state in ("A","G"):
            with np.load(directory/"normalized.npz",allow_pickle=False) as data:
                normalized[state]={key:data[key] for key in ("python_q","python_f","apdl_q","apdl_f")}
    changes=[]
    for state in "MAG":
        for key,delta in (("K",dk[take]),("M",dm[take] if state!="M" else np.zeros_like(health["M"]))):
            actual=matrices[state][key]-matrices["H"][key]
            theory=_ff(models[state],key)-health[key]
            for source,value in (("MAPDL",actual),("Python",theory)):
                err=_error(value,delta,health[key])
                changes.append(dict(state=state,matrix=key,source=source,
                                    target_norm=float(np.linalg.norm(delta)),**err))
    a,g=normalized["A"],normalized["G"]
    comparison={source:_mode_comparison(_ff(models["A"],"M"),a[source+"_f"],a[source+"_q"],
                                         g[source+"_f"],g[source+"_q"]) for source in ("python","apdl")}
    return dict(passed=all(x["passed"] for x in changes+list(comparison.values())),
                anchor_member=anchor,changes=changes,A_vs_G=comparison)


def _legacy_full():
    """Read the pinned static grid_625 .full, independently derive the 428x428 Kff."""
    old=LEGACY/"grid_625.json"
    _require(fingerprint(old)["sha256"]=="EC731A2B42D619ECAC4E2293A051B7527FBB87C79AEA80F2C7529A37BBC99C5E"
             and fingerprint(LEGACY_FULL)["sha256"]=="3B1443C109CA87435F302AB36F10343572821C94CAF1954B1952F85CF0E35A83",
             "prior_matrix_hash")
    data=ctl.read_json(old)["model"]
    xyz={node["id"]:np.asarray(node["xyz_m"]) for node in data["nodes"]}
    k,_,nodes,labels,header=read_full(LEGACY_FULL,modal=False)
    _require(k.shape==(435,435) and np.sum(labels>0)==428 and len(data["members"])==625,"prior_dimensions")
    ix={(int(n),int(abs(d))):i for i,(n,d) in enumerate(zip(nodes,labels,strict=True))}
    supports={(r["node"],data["node_dofs"].index(r["dof"])+1) for r in data["restraints"]}
    _require({p for p,i in ix.items() if labels[i]<0}==supports and set(nodes)==set(xyz),"prior_mapping")
    expected=np.zeros_like(k)
    for bar in data["members"]:
        i,j=bar["endpoints"]
        delta=xyz[j]-xyz[i]
        u=np.concatenate((-delta,delta))
        dofs=[ix[n,d] for n in (i,j) for d in (1,2,3)]
        factor=bar["nominal_modulus"]*bar["nominal_area"]/np.linalg.norm(delta)**3
        expected[np.ix_(dofs,dofs)] += factor*np.outer(u,u)
    free=np.flatnonzero(labels>0)
    ff=np.ix_(free,free)
    diff=_error(k[ff],expected[ff])
    return dict(actual="accept" if diff["passed"] else "prior_K_mismatch",header=header,
                source=LEGACY_FULL.relative_to(ctl.ROOT).as_posix(),restrained=len(supports),error=diff)


def _rod(lumped):
    m=12.
    mass=np.eye(6)*(m/2) if lumped else _bar_mass(m)
    pos=np.array([1,0,0,1,0,0])
    neg=np.array([1,0,0,-1,0,0])
    rigid=float(pos@mass@pos)
    opposed=float(neg@mass@neg)
    _require(rigid==m,"incorrect_rigid_mass")
    return dict(actual="accept" if opposed==m/3 else "wrong_consistent_mass",opposed=opposed,
                rigid=rigid,one_third=m/3)


def _pair_control(which):
    # The 8/9 pair belongs to one exact eigenspace. Mode 10 is the gap witness.
    freq=np.array([1.,2.,3.,4.,5.,6.,7.,8.,8.,12.])
    m=np.diag(np.arange(1,11,dtype=float))
    q=np.diag(1/np.sqrt(np.diag(m)))
    changed=freq.copy()
    other=q.copy()
    if which=="rotate":
        other[:,7:9]=other[:,7:9]@np.array([[.6,.8],[-.8,.6]])
    if which=="frequency":
        changed[2] *= 1.05
    if which=="cut":
        try:
            _selection(changed[:8],len(m))
        except ValueError as error:
            return dict(actual=str(error),count=8,full_cluster=_selection(freq,len(m)))
        return dict(actual="accept")
    if which=="missing":
        omitted=m.copy()
        omitted[9,9]-=7.
        err=_error(omitted,m)
        return dict(actual="accept" if err["passed"] else "M_ff_mismatch",error=err)
    result=_mode_comparison(m,freq,q,changed,other)
    return dict(actual="accept" if result["passed"] else "modal_frequency_or_shape",detail=result)


def fixture_cases():
    return {
        "D-MOD-01":("单杆一致质量反向平移","accept",lambda:_rod(False)),
        "D-MOD-02":("同总质量但错用集中质量","wrong_consistent_mass",lambda:_rod(True)),
        "D-MOD-03":("重根簇内旋转不改子空间","accept",lambda:_pair_control("rotate")),
        "D-MOD-04":("漏加节点质量","M_ff_mismatch",lambda:_pair_control("missing")),
        "D-MOD-05":("独立根频移百分之五","modal_frequency_or_shape",lambda:_pair_control("frequency")),
        "D-MOD-06":("第八阶截断八九阶重根簇","truncated_cluster",lambda:_pair_control("cut")),
        "D-MOD-07":("历史 SMP 二进制矩阵三角恢复、压缩窗口和方程映射","accept",_legacy_full),
    }
