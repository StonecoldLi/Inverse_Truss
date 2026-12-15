"""Deterministic Phase 2 geometry, loading and paired damage designs."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

PHASE1 = Path(__file__).resolve().parents[1] / "phase1"
sys.path.insert(0, str(PHASE1))

from benchmarks import Case, Element, LoadCase, Model, NodalLoad, dofs, supports_321

SEED = 20261121
LEVELS = (.05, .10, .15, .20, .30, .40, .50)


@dataclass(frozen=True)
class Group:
    id: str
    subtype: str
    role: str
    cases: tuple[Case, ...]
    regions: dict[int, str]
    geometry: dict


def normalized_loads(nodes, available):
    keys = list(available)
    xyz = np.array([nodes[node] for node in keys])
    fraction = (xyz[:, :2] - xyz[:, :2].min(axis=0)) / np.maximum(np.ptp(xyz[:, :2], axis=0), 1e-9)
    settings = (
        ("vertical", (.45, .60), (0., 0., -1.)),
        ("side", (.70, .30), (.12, .95, -.22)),
        ("eccentric", (.20, .82), (.70, -.18, -.68)),
    )
    loads = []
    for name, location, direction in settings:
        node = keys[np.argmin(np.sum((fraction - location)**2, axis=1))]
        force = 2000. * np.array(direction) / np.linalg.norm(direction)
        loads.append(LoadCase(name, (NodalLoad(node, tuple(map(float, force))),)))
    return tuple(loads)


def make_elements(edges):
    elements, roles, regions = [], {}, {}
    for index, (start, end, role, region, area) in enumerate(edges, 1):
        elements.append(Element(index, index, (start, end), area))
        roles[index] = role
        regions[index] = region
    keys = {tuple(sorted(element.nodes)) for element in elements}
    if len(keys) != len(elements):
        raise ValueError("Duplicate member in generated model")
    return tuple(elements), roles, regions


def truss_geometry(name, variant, rng, *, bays=None):
    if bays is None:
        bays = 3 + variant
    length, width, depth = rng.uniform(5.5, 8.4), rng.uniform(1.35, 2.30), rng.uniform(.85, 1.50)
    station = np.linspace(0., length, bays + 1)
    taper = rng.uniform(.82, 1.17, size=bays+1)
    ids = {(i, j): 100 + 4*i + j for i in range(bays + 1) for j in range(4)}
    corners = ((0,0), (1,0), (1,1), (0,1))
    nodes = {key: (float(station[i]), y * width, float(z * depth * taper[i]))
             for (i,j),key in ids.items() for y,z in (corners[j],)}
    edges = []

    def append(a,b,role,region):
        area = .0012 if role == "chord" else .00075
        edges.append((ids[a], ids[b], role, region, area))

    for i in range(bays + 1):
        for j in range(4):
            append((i,j), (i,(j+1)%4), "cross_frame", f"cross_frame_{min(i,bays-1)//2}")
        append((i,0), (i,2), "cross_brace", f"cross_frame_{min(i,bays-1)//2}")
    for i in range(bays):
        for j in range(4):
            zone = f"bay_{i//2}_{('near','far','far','near')[j]}"
            append((i,j),(i+1,j),"chord",zone)
            k = (j+1)%4
            a,b = ((i,j),(i+1,k)) if i%2 == 0 or variant == 0 else ((i,k),(i+1,j))
            append(a,b,"side_brace",zone)
    elements, roles, regions = make_elements(edges)
    constraints = supports_321(ids[0,0],ids[bays,0],ids[0,1])
    loads = normalized_loads(nodes, (ids[i,j] for i in range(1,bays) for j in (2,3)))
    return Model(name,"space_truss",nodes,elements,constraints,loads,8,roles), regions, {
        "bays":bays, "length_m":length,"width_m":width,"depth_m":depth}


def grid_geometry(name, variant, rng, *, shape=None):
    rows, cols = (4 + variant, 4) if shape is None else shape
    length, width, depth = rng.uniform(5.3,8.5), rng.uniform(4.2,6.7), rng.uniform(.82,1.45)
    dx,dy = length/(rows-1), width/(cols-1)
    top = {(i,j): 201 + i*cols + j for i in range(rows) for j in range(cols)}
    lower = {(i,j): 401 + i*(cols-1) + j for i in range(rows-1) for j in range(cols-1)}
    nodes = {node:(i*dx,j*dy,depth) for (i,j),node in top.items()}
    nodes.update({node:((i+.5)*dx,(j+.5)*dy,0.) for (i,j),node in lower.items()})
    edges = []

    def append(a,b,role):
        x=(nodes[a][0]+nodes[b][0])/2
        # Regions are known nominal subdivisions, independent of damage.
        region=f"{role}_{'low_x' if x <= length/2 else 'high_x'}"
        edges.append((a,b,role,region,.00075 if role=="web" else .0011))

    for layer, role in ((top,"upper_chord"),(lower,"lower_chord")):
        for (i,j),node in layer.items():
            direction = -1 if variant and role == "upper_chord" and i%2 else 1
            for di,dj in ((1,0),(0,1),(1,direction)):
                if (i+di,j+dj) in layer:
                    append(node,layer[i+di,j+dj],role)
    for (i,j),node in lower.items():
        for di,dj in ((0,0),(0,1),(1,0),(1,1)):
            append(node,top[i+di,j+dj],"web")
    elements,roles,regions=make_elements(edges)
    constraints=supports_321(top[0,0],top[rows-1,0],top[0,cols-1])+dofs(top[rows-1,cols-1],(2,))
    load_nodes=(top[i,j] for i in range(1,rows-1) for j in range(1,cols-1))
    loads=normalized_loads(nodes,load_nodes)
    return Model(name,"double_layer_grid",nodes,elements,constraints,loads,8,roles),regions,{
        "rows":rows,"cols":cols,"length_m":length,"width_m":width,"depth_m":depth}


def independent_roof():
    """Tapered cambered two-layer roof built from triangulated prisms around a skylight."""
    nx, ny = 7, 6
    points = {}
    for i in range(nx):
        u = i/(nx-1)
        for j in range(ny):
            v=j/(ny-1)
            x = 36*u
            y = (v-.5)*24*(1-.28*u)+1.8*u
            camber=1.9*(1-(2*v-1)**2)+.50*np.sin(np.pi*u)
            points[i,j] = (x, y, camber)
    triangles = []
    for i in range(nx-1):
        for j in range(ny-1):
            if (i,j) in {(2,2),(3,2)}:
                continue
            a,b,c,d=(i,j),(i+1,j),(i+1,j+1),(i,j+1)
            if (i+j)%2:
                triangles.extend([(a,b,d),(b,c,d)])
            else:
                triangles.extend([(a,b,c),(a,c,d)])
    used=sorted({v for tri in triangles for v in tri})
    upper={p:1101+k for k,p in enumerate(used)}
    lower={p:2101+k for k,p in enumerate(used)}
    nodes={upper[p]:(*points[p][:2],points[p][2]+2.0+.15*np.sin(p[0])) for p in used}
    nodes.update({lower[p]:points[p] for p in used})
    segments = sorted({tuple(sorted(pair)) for tri in triangles for pair in combinations(tri,2)})
    edges=[]

    def append(a,b,role):
        coords=(np.array(nodes[a])+nodes[b])/2
        sector=f"{'west' if coords[0]<18 else 'east'}_{'south' if coords[1]<0 else 'north'}"
        edges.append((a,b,role,f"{sector}_{role}",.0025 if role=="web" else .004))

    for a,b in segments:
        append(upper[a],upper[b],"upper_chord")
        append(lower[a],lower[b],"lower_chord")
        append(lower[a],upper[b],"web")
    for p in used:
        append(lower[p],upper[p],"web")
    elements,roles,regions=make_elements(edges)
    # Horizontal anchors and vertical restraints at six lower-layer stations.
    a,b = lower[0,0],lower[nx-1,0]
    supports=dofs(a,(0,1,2))+dofs(b,(1,2))
    for p in ((0,ny-1),(2,0),(4,ny-1),(nx-1,ny-1)):
        supports+=dofs(lower[p],(2,))
    load_nodes=(upper[p] for p in used if 0<p[0]<nx-1 and 0<p[1]<ny-1)
    model=Model("airport_roof","airport_style_roof",nodes,elements,supports,
                normalized_loads(nodes,load_nodes),8,roles)
    return model,regions,{"length_m":36,"max_width_m":24,"taper_fraction":.28,
                          "two_skylight_cells":True,"lower_support_stations":6}


def member_sets(model,rng):
    edges={element.member_id:set(element.nodes) for element in model.elements}
    ids=np.array(list(edges))
    roles=sorted(set(model.member_roles.values()))
    singles=[int(rng.choice([i for i,role in model.member_roles.items() if role==name]))
             for name in rng.choice(roles,min(len(roles),3),replace=False)]
    while len(singles)<3:
        singles.append(int(rng.choice([i for i in ids if i not in singles])))
    design=[(x,) for x in singles]
    for count,adjacent in ((2,True),(2,False),(3,True),(3,False)):
        for _ in range(3000):
            choice=tuple(int(x) for x in rng.choice(ids,count,replace=False))
            interactions=sum(bool(edges[a]&edges[b]) for a,b in combinations(choice,2))
            connected=interactions>=count-1
            if (adjacent and connected) or (not adjacent and interactions==0):
                design.append(choice)
                break
        else:
            raise ValueError(f"Cannot construct damage combination for {model.id}")
    return design


def case_group(model,regions,geometry,subtype,role,rng,intermediate=False):
    healthy=Case(model.id+"_h",model)
    paired=[]
    for i,members in enumerate(member_sets(model,rng),1):
        losses={member:float(rng.choice(LEVELS)) for member in members}
        paired.append(Case(f"{model.id}_d{i}",model,losses,healthy.id))
    if intermediate:
        paired.append(Case(model.id+"_intermediate",model,{next(iter(paired[0].area_losses)):.125},healthy.id))
    return Group(model.id,subtype,role,(healthy,*paired),regions,geometry)


def groups():
    for tag,builder in (("tr",truss_geometry),("gr",grid_geometry)):
        for variant in range(2):
            for number in range(5):
                rng=np.random.default_rng(SEED+(0 if tag=="tr" else 200)+20*variant+number)
                key=f"{tag}{variant+1}_{number+1:02d}"
                model,regions,geometry=builder(key,variant,rng)
                role="calibration" if number<2 else "evaluation"
                yield case_group(model,regions,geometry,f"{tag}{variant+1}",role,rng,
                                 intermediate=variant==1 and number==4)
    model,regions,geometry=independent_roof()
    yield case_group(model,regions,geometry,"independent_cambered_roof","external_diagnostic",
                     np.random.default_rng(SEED+999))
