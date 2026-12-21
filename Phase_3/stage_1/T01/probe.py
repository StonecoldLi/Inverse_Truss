"""Visible-only, deterministic interface probe. No source, label or verification imports."""
import os
import sys
import hashlib
import json
for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

LOADS = ("C06", "W+X")
GEOM = ("xyz_m connectivity node_ids member_ids member_role fixed free area_m2 E_Pa "
        "density_kg_m3 length_m ball_mass_kg other_mass_kg gravity_m_s2").split()
UNITS = "m,N,kg,Pa"
FIELDS = {"load", "q", "axis", "unit", "nodes", "sigma_mm", "current", "is_valid",
          "baseline", "baseline_valid"}

def encode(obj):
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def unpack(vals, flags, n):
    require(len(vals) == len(flags) == n, "reading count")
    for x, valid in zip(vals, flags):
        require(type(valid) is bool and
                ((valid and type(x) in (float, int) and np.isfinite(x)) or
                 (not valid and x is None)), "missingness")
    return np.array([0.0 if x is None else x for x in vals]), np.asarray(flags)

# Derived once from the verified T01-1.1 nominal models, never from incoming data.
# Geometry in SI and the physical sensor sequence are invariant to numbering.
APPROVED_PHYSICAL = frozenset("""
0412b7abb48dee7cd4464e7ad1f7c019dcd14dca232eac058d80f52e3481df0e
0867a4ce64bd313dd168d33810be27d395ba326fddf2d7708e8791a62afb8e9a
0cd6e0aaa1226b7591cad527eee92fb0db6a315c9e0e673e41d9da1b75355545
4c4e0a3a114fedcdd15263a1f192a2de2b9ec0ba0a82b85be2931e6d3b64cee7
5279fc9c24bef14b33f42c519702f6a4772efe8ba9e9cc19bfc0ad9a520f9ac8
66ae3c20eb4ceb31b7326a9f14739f80819402c1e5e182ce8008b668e4ba1786
6af18872ee9636f473d195381bccacefb2d620f42e0153f324327abeb1ae5b33
6f12b5092a1d5092263dae9852cec0209c75751ee6372ac15159738fc05a43be
8705d47b8b310ba732322b0ce17538f771df157b3d5e2e4b51d24e1d3a071e7f
8b7d91c9c8b208695718fbccbe836471b55b70ef815f8a0dcbd28ff1a86adeef
91ea1d769775d03f67832ed421fa513ad46d0b4c82e19014017436c4b628c342
94a7769d9ae9413a6e76f8b24700b7f2f09605d9b012eefb48fcb80353e5675c
9d101dca2b0043abe44ba5ccd4e83a15e703b02a5c990712b432f743cffe964d
a1e90a4c752ddd159dd4d37eae736cd28041b149a5f9ab64ae0bdf9e639a13d4
a55cf4eb773d092bc7040d7db8c5a29f5be11d726c647609747feb630b82cdcd
af1f7b1963c9741161c34226f45f8f28b2b56246b1761f44c846b8bb09f899e8
af979f8359fc54a5f74ec84b299d1ae51be0f15f11dc4b3575918208666fdbf5
b8a9ddfab608db72106332353697c1e69cfc521ff06adeb0e674b081772ca0a8
be79d130acbed03618f2fd79193f4af79eab9d8b00450cf609336bcd762e7e13
d264d8831b781843842cc23a9e7dc4f3aff311d1b80bed7f576d3dd9f21d6ac1
d54faa21544ace59493040c2b82e8bfccaf5615b8cf3c3bd1de43e3d28a7b68a
d6c7b781109516b58efce9384a185c745a9fb292ed130e93f4816461c6c87157
dabb8d45911c842957c996d523c0a6362c1979cf34cf43c2b896d911a458be7b
e963dee783b32165c8e433f43e0f2a3af50a53a10823d846f20e78f3d9bde46f
f00af5620d92ced5e7e37e6b20078ca98ed1b2786963ac1fb32b86c22c923c1d
""".split())

def physical_ref(m):
    """Canonicalize the nominal graph by coordinate, independent of IDs and row order."""
    xyz = m["xyz_m"]
    order = sorted(range(len(xyz)), key=xyz.__getitem__)
    rank = {old:new for new,old in enumerate(order)}
    ids = {key:i for i,key in enumerate(m["node_ids"])}
    fixed = sorted(3*rank[d//3]+d%3 for d in m["fixed"])
    nodes = [(xyz[i],m["ball_mass_kg"][i],m["other_mass_kg"][i],
              *(m["load_N"][load][i] for load in LOADS)) for i in order]
    bars = sorted((sorted((rank[i],rank[j])),m["member_role"][k],m["length_m"][k],
                   m["area_m2"][k],m["E_Pa"][k],m["density_kg_m3"][k])
                  for k,(i,j) in enumerate(m["connectivity"]))
    sensors = [rank[ids[k]] for k in m["sensors"]]
    return sha(encode([m["units"],nodes,bars,fixed,m["gravity_m_s2"],sensors,m["sigma_mm"]]))

def numeric(value, shape, name, integer=False):
    arr = np.asarray(value)
    require(arr.shape==shape and arr.dtype.kind in ("iu" if integer else "iuf")
            and np.isfinite(arr).all(),name)
    # Conversion alone would silently treat mixed JSON booleans as 0/1.
    require(all(type(v) in ((int,) if integer else (int,float)) for v in
                np.asarray(value,dtype=object).flat),name)
    return arr if integer else arr.astype(np.float64,copy=False)

def validate_physics(m):
    """Local consistency checks apply even when a sender recomputes the packet digest."""
    for k in ("node_ids","member_ids","sensors"):
        values=m[k]
        require(isinstance(values,list) and values and all(type(x) is str and x for x in values)
                and len(set(values))==len(values),k)
    n,r=len(m["node_ids"]),len(m["member_ids"])
    xyz=numeric(m["xyz_m"],(n,3),"xyz_m")
    require(len(set(map(tuple,xyz)))==n,"coincident nodes")
    ij=numeric(m["connectivity"],(r,2),"connectivity",True)
    require(ij.min()>=0 and ij.max()<n and (ij[:,0]!=ij[:,1]).all()
            and len(set(map(tuple,np.sort(ij,axis=1))))==r,"topology")
    require(len(m["member_role"])==r and all(role in ("upper_chord","lower_chord","web")
                                               for role in m["member_role"]),"member role")
    for k in ("length_m","E_Pa","area_m2","density_kg_m3"):
        require((numeric(m[k],(r,),k)>0.).all(),k)
    L=np.linalg.norm(xyz[ij[:,1]]-xyz[ij[:,0]],axis=1)
    require(np.allclose(L,m["length_m"],rtol=0.,atol=1.e-12),"geometric length")
    for k in ("ball_mass_kg","other_mass_kg"):
        require((numeric(m[k],(n,),k)>=0.).all(),k)
    numeric(m["gravity_m_s2"],(3,),"gravity")
    for load in LOADS:
        numeric(m["load_N"][load],(n,3),"load rows")
    require((numeric(m["sigma_mm"],(2,),"sigma")>=.01).all(),"sigma")
    numeric(m["fixed"]+m["free"],(3*n,),"partition",True)
    require(sorted(m["fixed"]+m["free"])==list(range(3*n)),"partition")
    z={d//3 for d in m["free"] if d%3==2}
    lookup={k:i for i,k in enumerate(m["node_ids"])}
    require(len(m["sensors"])==(len(z)+9)//10 and all(lookup.get(k) in z for k in m["sensors"]),"layout")
    return xyz,ij,np.array([lookup[k] for k in m["sensors"]])

class Probe:
    """Require packet integrity, local physical consistency and independent registration."""
    def __init__(self, m, registered):
        require(set(m) == set(GEOM) | {"units", "load_N", "sensors", "sigma_mm"}, "nominal fields")
        require(m["units"] == UNITS and set(m["load_N"]) == set(LOADS), "SI / loads")
        require(sha(encode(m)) == registered, "nominal registration")
        self.ref = registered
        xyz,ij,loc = validate_physics(m)
        self.physical = physical_ref(m)
        require(self.physical in APPROVED_PHYSICAL,"unregistered physical model")
        self.keys = tuple(m["member_ids"])
        self.nodes = tuple(m["sensors"])
        self.sigma = tuple(m["sigma_mm"])
        # Fixed positive weights. Values are synthetic regression checks, never predictions.
        mid = 0.5*(xyz[ij[:,0]]+xyz[ij[:,1]])
        delta = mid[:,None,:] - xyz[loc][None,:,:]
        self.weights = 1.0/(1.0+(delta**2).sum(axis=2))

    def run(self, obs):
        require(set(obs) == {"model", "readings"} and obs["model"] == self.ref, "packet fields")
        require(len(obs["readings"]) == 2, "two loads")
        n = len(self.nodes)
        z = np.zeros(n)
        used = 0
        for j, row in enumerate(obs["readings"]):
            require(set(row) == FIELDS, "reading fields")
            require(row["load"] == LOADS[j], "load")
            require(row["unit"] == "mm", "unit")
            require(row["q"] == "u" and row["axis"] == "Z" and
                    tuple(row["nodes"]) == self.nodes, "channel")
            require(row["sigma_mm"] == self.sigma[j], "sigma")
            x, ok = unpack(row["current"], row["is_valid"], n)
            b, bk = unpack(row["baseline"], row["baseline_valid"], n)
            keep = ok & bk
            used += int(keep.sum())
            z[keep] += (j+1)*(x[keep]-b[keep])/(np.sqrt(2.)*self.sigma[j])
        require(used > 0, "no pairs")
        scores = (self.weights*z[None,:]).sum(axis=1)
        require(np.isfinite(scores).all(), "nonfinite")
        return scores, used

def result(scores, used):
    return {"paired":used, "members":len(scores), "vector_sha256":sha(scores.astype("<f8").tobytes()),
            "first_three":scores[:3].tolist()}

def envelope(x):
    require(set(x)=={"registered","nominal","observations"}, "envelope")
    p=Probe(x["nominal"],x["registered"])
    return [result(*p.run(obs)) for obs in x["observations"]]

def main():
    # Thread metadata uses stderr only in the audited build. No dependency in minimal replay.
    audit = sys.argv[1:]==["--thread-report"]
    require(audit or len(sys.argv)==1, "worker arguments")
    if audit:
        import threadpoolctl
        np.dot(np.ones((2,2)),np.ones((2,2)))
        def read_threads():
            libs=threadpoolctl.threadpool_info()
            require(libs and all(t["num_threads"]==1 for t in libs),"worker native threads")
            return libs
        before=read_threads()
    # With imports complete, the worker needs only stdin/stdout, including in batch mode.
    def deny(event, args):
        if event in {"open","os.listdir","os.scandir","subprocess.Popen","os.system","socket.connect"}:
            raise PermissionError("stdin only")
    sys.addaudithook(deny)
    try:
        open(__file__, "rb")
    except PermissionError as exc:
        require(str(exc)=="stdin only", "worker read guard")
    else:
        raise RuntimeError("worker read guard disabled")
    batches=packets=0
    for line in sys.stdin.buffer:
        if not line.strip():
            continue
        rows = envelope(json.loads(line))
        batches+=1
        packets+=len(rows)
        print(json.dumps(rows, separators=(",",":")), flush=True)
    if audit:
        report=dict(pid=os.getpid(),batches=batches,packets=packets,
                    before=before,after=read_threads(),threadpoolctl=threadpoolctl.__version__)
        print(json.dumps(report),file=sys.stderr,flush=True)

if __name__ == "__main__":
    main()
