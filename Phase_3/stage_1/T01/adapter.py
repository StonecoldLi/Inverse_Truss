"""Trusted conversion after archive join. Only probe.py belongs on the visible side."""
import numpy as np
from probe import GEOM, LOADS, UNITS, sha, encode, require
from gate import Model, Mask, FIELDS

SLOTS = ("direct_combo__C06", "basis__W+X")
FN = ["H__"+s+"_F" for s in SLOTS]
BEAM = ("nu", "outer_diameter_m", "wall_m")
ROLES = ("upper_chord", "lower_chord", "web")
STATES = ("H", "M1", "M2", "M3", "G1", "G2", "G3")

def fps(xyz, pool, first=None):
    """Ordered archive indices. Near ties are a diagnostic only, never used to select."""
    pool=np.asarray(pool)
    points=xyz[pool]
    j=0 if first is None else int(np.flatnonzero(pool==first)[0])
    chosen=[int(pool[j])]
    nearest=((points-points[j])**2).sum(axis=1)
    nearest[j]=-1.
    equal=near=0
    for _ in range(1,(len(pool)+9)//10):
        j=int(np.argmax(nearest))
        d2=nearest[j]
        equal+=int(np.count_nonzero(nearest==d2)>1)
        near+=int(np.count_nonzero(d2-nearest<=1.e-12*max(1.,d2))>1)
        chosen.append(int(pool[j]))
        nearest=np.minimum(nearest,((points-points[j])**2).sum(axis=1))
        nearest[j]=-1.
    return chosen,equal,near

def layout(a):
    """Select once in archive order. Use the registered nodes for every derivative."""
    chosen,_,_=fps(a.x["xyz_m"],a.f[a.f%3==2]//3)
    return [str(i) for i in a.x["node_ids"][chosen]]

def check_layout(a,b,pn,sensors,renamed,reg):
    """Test the physical mapping. Re-selection is a counterfactual, never a new input."""
    xyz=a.x["xyz_m"]
    original,exact,near=fps(xyz,a.f[a.f%3==2]//3)
    require(original==[a.nodes[s] for s in sensors],"archive layout")
    restored=[int(pn[b.nodes[s]]) for s in renamed]
    require(restored==original,"physical sensor sequence")
    pool=pn[b.f[b.f%3==2]//3]
    replay=fps(xyz,pool)[0]
    anchored=fps(xyz,pool,first=original[0])[0]
    def names(rows):
        return "|".join(a.x["node_ids"][rows])
    return dict(tag=a.tag,physical_ref=reg,points=len(original),steps=len(original)-1,
                exact_ties=exact,near_including_exact=near,registered=names(original),
                mapped=names(restored),rerun=names(replay),same_first=names(anchored),
                rerun_replaced=len(set(original)-set(replay)),
                same_first_replaced=len(set(original)-set(anchored)),
                same_first_order_changed=int(anchored!=original))

def getmask(a, sensors):
    return Mask(a, [("u",key,"Z","mm") for key in sensors], baseline_visible=True)

def register(a, nodes, sigma):
    m = {k:a.x[k].tolist() for k in GEOM}
    m.update(units=UNITS, load_N={k:a.x[f].tolist() for k,f in zip(LOADS,FN)},
             sensors=nodes, sigma_mm=sigma)
    return m, sha(encode(m))

def nominal(tag, x):
    fields = {k:x[k] for k in FIELDS}
    a = Model(tag, fields)
    require(len(FIELDS)==23 and not set(BEAM)&set(FIELDS), "gate.FIELDS")
    require(len(set(tuple(sorted(e)) for e in a.x["connectivity"]))==a.m, "duplicate edge")
    require(set(x["member_role"]) == set(ROLES), "roles")
    for k, val in [("density_kg_m3",7850.),("E_Pa",206.e9),("ball_mass_kg",5.),("other_mass_kg",2.)]:
        require(np.all(x[k]==val), k)
    require(np.array_equal(x["gravity_m_s2"], [0,0,-9.81]), "gravity")
    D, L, W = [x["H__basis__"+s+"_F"] for s in ("D","Lr","W+X")]
    require(np.allclose(D+.75*L+.45*W, x[FN[0]], rtol=0.,atol=1e-8), "load combination")
    for k in BEAM:
        require(x[k].shape==(a.m,) and np.isfinite(x[k]).all(), k)
    require(np.allclose(np.pi*x["wall_m"]*(x["outer_diameter_m"]-x["wall_m"]),
                        x["area_m2"], rtol=1e-12, atol=0.), "tube area")
    return a, fields

def check_label(a, x, state, meta):
    d = meta["d"]
    mode = state[0]
    require(meta["mode"]==mode, "mode")
    v = np.ones(a.m)
    if mode=="H":
        require(meta["members"]==[] and d==0, "healthy")
    else:
        require(len(meta["members"])==1 and 0<d<=.80, "single rod")
        rod = meta["members"][0]
        require(rod in a.members and a.x["member_role"][a.members[rod]]==ROLES[int(state[1])-1], "role")
        v[a.members[rod]] -= d
    E = a.x["E_Pa"]*(v if mode=="M" else 1.)
    A = a.x["area_m2"]*(v if mode=="G" else 1.)
    mass = a.x["density_kg_m3"]*A*a.x["length_m"]
    for k, expected in (("E",E),("A",A),("mass",mass),("Aweight",A)):
        require(np.array_equal(x[state+"__"+k],expected), "effective "+k)

def joined(x, y, state, meta, path, order):
    # Raw full-field vectors remain on the trusted side. Only selected u entries cross.
    raw = dict(truth_member=meta["members"], truth_d=meta["d"], mechanism=meta["mode"],
               state_id=meta["state_id"], state_name=state, path=path, order=order)
    for k in ("E","A","mass","Aweight"):
        raw[k] = x[state+"__"+k]
    raw["EA_over_L"] = raw["E"]*raw["A"]/x["length_m"]
    for j, s in enumerate(SLOTS):
        key = state+"__"+s
        raw["F"+str(j)] = x[key+"_F"]
        raw["delta_F"+str(j)] = raw["F"+str(j)]-x[FN[j]]
        for q in ("u","N","R"):
            raw[q+str(j)] = y[key+"_"+q]
            raw["baseline_"+q+str(j)] = y["H__"+s+"_"+q]
    return raw

def project(raw, model, ref, mask):
    """Projection is by approved free-DOF slots, independent of any truth field."""
    n = len(model["sensors"])
    require(mask.visible is True and mask.rows == tuple(("u",node,"Z","mm") for node in model["sensors"])
            and mask.slots.shape == mask.weights.shape == (n,) and np.all(mask.weights==1000.),
            "mask registration")
    for slot, node in zip(mask.slots,model["sensors"]):
        require(0 <= slot < len(model["free"]), "mask slot")
        dof = model["free"][slot]
        require(dof%3==2 and model["node_ids"][dof//3]==node, "mask slot")
    rows = []
    for j, name in enumerate(LOADS):
        x = raw["u"+str(j)][mask.slots]*mask.weights
        b = raw["baseline_u"+str(j)][mask.slots]*mask.weights
        require(np.isfinite(x).all() and np.isfinite(b).all(), "observed values")
        rows.append(dict(load=name, q="u", axis="Z", unit="mm", nodes=model["sensors"],
                         sigma_mm=model["sigma_mm"][j], current=x.tolist(), is_valid=[True]*len(x),
                         baseline=b.tolist(), baseline_valid=[True]*len(b)))
    return dict(model=ref, readings=rows)

def renumber(a, x, sensors, rng):
    """Reindex geometry, rename identifiers and reorder the DOFs before slicing u again."""
    pn, pm = rng.permutation(a.n), rng.permutation(a.m)
    inv = np.argsort(pn)
    r = {k:a.x[k] for k in FIELDS}
    old = dict(r)
    for k in ("xyz_m","ball_mass_kg","other_mass_kg",*[k for k in FIELDS if k.endswith("_F")]):
        r[k] = old[k][pn]
    for k in ("member_role","area_m2","E_Pa","length_m","density_kg_m3"):
        r[k] = old[k][pm]
    r["node_ids"] = np.array(["n%d"%i for i in rng.permutation(a.n)])
    r["member_ids"] = np.array(["b%d"%i for i in rng.permutation(a.m)])
    r["connectivity"] = inv[old["connectivity"][pm,::-1]]
    for k in ("fixed","free"):
        f = old[k]
        r[k] = np.sort(3*inv[f//3]+f%3)
        require(np.array_equal(np.sort(3*pn[r[k]//3]+r[k]%3),np.sort(f)), "DOF restore")
    b = Model("alias",r)
    member_map = {str(r["member_ids"][i]):str(old["member_ids"][q]) for i,q in enumerate(pm)}
    restore = np.array([a.members[member_map[key]] for key in b.x["member_ids"]])
    require(np.array_equal(pn[b.x["connectivity"]][:,::-1],old["connectivity"][restore]),"endpoints")
    side = {str(k):tuple(x[q][j] for q in BEAM) for j,k in enumerate(old["member_ids"])}
    for k in BEAM:
        require(np.array_equal(x[k][pm],[side[member_map[key]][BEAM.index(k)] for key in b.x["member_ids"]]),k)
    for f in FN:
        require(np.array_equal(b.x[f][inv],a.x[f]), "load restore")
    oldfree = {int(d):i for i,d in enumerate(a.f)}
    take = np.array([oldfree[int(3*pn[d//3]+d%3)] for d in b.f])
    renamed = [str(b.x["node_ids"][inv[a.nodes[k]]]) for k in sensors]
    return b, renamed, take, np.argsort(restore), pn, pm
