"""Read-only MAPDL 2021 R2 SMP .full decoder adapted for 02 LINK180/MASS21 (S5, <=5000 equations).

Header positions and table layout: v212/ansys/customize/include/fdfull.inc.
The two sparse-record layouts were checked against the format descriptions in
https://github.com/ansys/pymapdl-reader/blob/main/ansys/mapdl/reader/cython/binary_reader.cpp
and the symbolic header against https://github.com/ansys/pymapdl-reader/blob/main/ansys/mapdl/reader/full.py .
The full mass is checked before slicing. No missing entry is filled from a reference model.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from struct import unpack

import numpy as np

from Phase_2.src.p2_schema.gate_guard import fingerprint


def _check(valid, message):
    if not valid:
        raise ValueError("full_" + message)


def _expand(payload, dtype, packing):
    """Validate bit masks / sparse windows, including constant DOF windows."""
    if packing == 0:
        return np.frombuffer(payload, dtype=dtype)
    n, code = unpack("<iI", payload[:8])
    _check(0 < n <= 1000000, "sparse_dimension")
    values = np.zeros(n, dtype=dtype)
    cursor = 8
    if packing == 1:
        _check(n <= 32 and code < 1 << n, "bitmask")
        indices = [k for k in range(n) if code & (1 << k)]
        _check(cursor + len(indices)*dtype.itemsize == len(payload), "bitmask_size")
        values[indices] = np.frombuffer(payload, dtype=dtype, offset=cursor)
    elif packing == 2:
        _check(code <= n, "window_count")
        touched = np.zeros(n, dtype=bool)
        for _ in range(code):
            loc, = unpack("<i", payload[cursor:cursor+4])
            cursor += 4
            run = 1
            if loc <= 0:
                run, = unpack("<i", payload[cursor:cursor+4])
                cursor += 4
            start, stop = abs(loc), abs(loc)+abs(run)
            _check(run and stop <= n and not touched[start:stop].any(), "window_bounds")
            touched[start:stop] = True
            items = max(1, run)
            values[start:stop] = np.frombuffer(payload, dtype=dtype, offset=cursor, count=items)
            cursor += items*dtype.itemsize
        _check(cursor == len(payload), "window_size")
    else:
        raise ValueError("full_unsupported_compression")
    return values


class _File:
    def __init__(self, fd):
        self.fd = fd
        self.encodings = Counter()

    def record(self, real=False):
        words, flags = unpack("<iI", self.fd.read(8))
        _check(0 <= words <= 1000000 and flags >> 31 == int(not real), "record_type_or_size")
        payload = self.fd.read(4*words)
        trailer, = unpack("<i", self.fd.read(4))
        _check(words == trailer, "record_trailer")
        # This build uses 32-bit integers and 64-bit reals.
        _check(not (flags & (1<<30)), "unexpected_single_precision")
        packing = (flags >> 27) & 7
        self.encodings[str(packing)] += 1
        result = _expand(payload, np.dtype("<f8" if real else "<i4"), packing)
        _check(np.isfinite(result).all(), "nonfinite")
        return result

    def seek(self, pointer):
        _check(pointer > 0, "missing_record")
        self.fd.seek(4*pointer)

    def matrix(self, neq, offset, terms):
        """One index record and one value record per equation, diagonal last."""
        self.seek(offset)
        out = np.zeros((neq, neq), dtype=np.float64)
        indicators = set()
        total = 0
        for j in range(neq):
            rows = self.record().astype(np.int64)-1
            values = self.record(real=True)
            _check(len(rows) == len(values) > 0 and rows[-1] == j, "matrix_diagonal")
            _check(np.unique(rows).size == len(rows) and rows.min() >= 0 and rows.max() < neq,
                   "matrix_indices")
            indicators.update(np.sign(rows[:-1]-j).tolist())
            _check(len(indicators) <= 1, "matrix_triangle")
            out[rows,j] = values
            out[j,rows] = values
            total += len(rows)
        _check(total == terms, "stored_terms")
        meta = dict(terms=total,offset_words=offset,diagonals=neq,nnz=int(np.count_nonzero(out)),
                    stored_indices="above" if -1 in indicators else "below" if indicators else "diagonal",
                    end_words=self.fd.tell()//4)
        return out, meta


def _job_names(standard, expected):
    """v212 standard header. Each 4-byte group of a string is stored backwards."""
    _check(standard.size >= 38, "missing_job_name")
    def name(start, words):
        return b"".join(standard[j:j+1].tobytes()[::-1] for j in range(start,start+words)).decode(
            "ascii").rstrip(" \x00")
    names = [name(14,2),name(30,8)]  # standard record excludes its two leading words
    _check(names == [expected,expected], "job_identity")
    return names


def read_full(path, *, modal=True, expected_name=None):
    """Read the binary file directly, preserving solver order and signed constraints."""
    with Path(path).open("rb") as fd:
        f = _File(fd)
        standard = f.record()
        h = f.record()
        _check(standard.size >= 10 and standard[0]==4 and h.size>=64 and h[0]==-4, "header")
        version = standard[9:10].tobytes()[::-1].decode("ascii")
        _check(version=="21.2", "build")
        names = _job_names(standard,expected_name or Path(path).stem) if modal else []
        neq, active, nmat, kan = map(int,h[1:5])
        _check(0 < active <= neq <= 5000 and h[6]*3 == neq and h[7]==3, "equations")
        _check(h[13]==0 and h[62]==0 and not h[20], "unsupported_structure")
        _check((nmat==2 and kan==2) if modal else (nmat==1 and kan==0), "analysis_type")
        _check(h[10]==0, "lumped_mass_requested")

        def count(lo, hi):
            return (int(h[lo]) & 0xffffffff) + (int(h[hi]) << 32)

        dof_labels = f.record()
        nodes = f.record()
        _check(dof_labels.tolist()==[1,2,3] and nodes.size==int(h[6])==int(h[32]) and
               np.unique(nodes).size==nodes.size and nodes.min()>0, "nodal_equivalence")
        f.seek(count(35,36))
        dofs = f.record()
        signs = f.record()
        _check(dofs.size==nodes.size and np.all(dofs==3) and len(signs)==neq and
               np.count_nonzero(signs > 0)==active and
               np.array_equal(np.abs(signs),np.tile(dof_labels,nodes.size)), "signed_dofs")
        k, k_info = f.matrix(neq,count(18,19),count(8,9))
        m, m_info = f.matrix(neq,count(26,27),count(33,21)) if modal else (None,None)
        info = dict(version=version,file=Path(path).name,sha256=fingerprint(path)["sha256"],
                    neqn=neq,free=active,kan=kan,matrix_count=nmat,lumpm=int(h[10]),keyuns=int(h[13]),
                    compression=dict(f.encodings),K=k_info,M=m_info,units={"K":"N/m","M":"kg"},
                    layout="fdfull.inc v212, SMP, 32-bit words, FP64 triangular records, diagonal last")
        if modal:
            info["embedded_job_names"]=names
        return k,m,np.repeat(nodes,3),signs,info


def full_mass_check(actual, expected, total, limit):
    """Compare complete mass and all three independent translations before taking Mff."""
    _check(actual.shape==expected.shape and actual.shape[0]%3==0 and total>0, "mass_dimension")
    rigid = np.tile(np.eye(3),(len(actual)//3,1))
    q = rigid.T@actual@rigid
    errors = np.abs(np.diag(q)-total)/total
    for axis,err in zip("XYZ",errors,strict=True):
        _check(err<=limit,"rigid_mass_"+axis)
    rel = float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    _check(rel<=limit,"mass_frobenius")
    return dict(M_full_SHA256=sha256(np.asarray(actual,dtype="<f8").tobytes()).hexdigest(),
                total_kg=float(total),translated_kg=np.diag(q).tolist(),
                translation_relative=errors.tolist(),full_relative=rel,limit=limit)


def mapped(path, model, *, expected_name, expected_mass, total_kg, limit):
    k,m,nodes,signs,meta = read_full(path,expected_name=expected_name)
    lookup = {int(node):i for i,node in enumerate(model["node_ids"])}
    _check(len(lookup)*3==len(nodes) and set(lookup)==set(nodes.tolist()),"model_node_ids")
    xyz = np.array([3*lookup[int(n)]+abs(int(d))-1 for n,d in zip(nodes,signs,strict=True)], dtype=int)
    _check(np.array_equal(np.sort(xyz[signs<0]),model["fixed"]) and
           np.array_equal(np.sort(xyz[signs>0]),model["free"]), "fixed_mapping")
    inverse = np.argsort(xyz)
    meta["full_mass"]=full_mass_check(m[np.ix_(inverse,inverse)],expected_mass,total_kg,limit)
    free = inverse[model["free"]]
    rows = [{"file_equation_1based":j+1,"node_id":str(int(nodes[j])),
             "dof":("UX","UY","UZ")[abs(int(signs[j]))-1],
             "constrained":bool(signs[j]<0),"model_dof_0based":int(xyz[j])} for j in range(len(nodes))]
    return k[np.ix_(free,free)],m[np.ix_(free,free)],rows,meta
