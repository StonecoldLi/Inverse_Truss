"""Deterministic engineering fixtures for the Phase 1 solver and USRP checks."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
ARCHIVE = WORKSPACE / "2D_Truss" / "test_1" / "dataset_v2"
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ZERO = (0.0, 0.0, 0.0)
E_STEEL = 2.10e11
RHO_STEEL = 7850.0
NU_STEEL = 0.30
Vec = tuple[float, float, float]


@dataclass(frozen=True)
class BeamSection:
    iy: float
    iz: float
    torsion: float
    shear_y: float
    shear_z: float


@dataclass(frozen=True)
class Element:
    id: int
    member_id: int
    nodes: tuple[int, int]
    area: float
    young: float = E_STEEL
    density: float = RHO_STEEL
    poisson: float = NU_STEEL
    beam: BeamSection | None = None
    orientation: Vec | None = None

    @property
    def kind(self):
        return "beam" if self.beam else "axial_bar"

    def current_area(self, losses):
        return self.area * (1 - losses.get(self.member_id, 0.0))


@dataclass(frozen=True)
class Restraint:
    node: int
    axis: Vec
    quantity: str = "translation"


@dataclass(frozen=True)
class NodalLoad:
    node: int
    force: Vec
    moment: Vec = ZERO


@dataclass(frozen=True)
class LoadCase:
    id: str
    actions: tuple[NodalLoad, ...]


@dataclass(frozen=True)
class Model:
    id: str
    family: str
    nodes: dict[int, Vec]
    elements: tuple[Element, ...]
    restraints: tuple[Restraint, ...]
    loads: tuple[LoadCase, ...]
    n_modes: int
    member_roles: dict[int, str] = field(default_factory=dict)

    @property
    def beam_nodes(self):
        return {node for element in self.elements if element.beam for node in element.nodes}


@dataclass(frozen=True)
class Case:
    id: str
    model: Model
    area_losses: dict[int, float] = field(default_factory=dict)
    healthy_reference: str | None = None
    archive_id: int | None = None

    def __post_init__(self):
        axial = {element.member_id for element in self.model.elements if not element.beam}
        if any(member not in axial or not 0 < loss < 1 for member, loss in self.area_losses.items()):
            raise ValueError("Section-loss labels require an axial physical member and 0 < loss < 1")
        if bool(self.area_losses) != bool(self.healthy_reference):
            raise ValueError("Damaged benchmark cases require a healthy reference")


def dofs(node, axes, quantity="translation"):
    return tuple(Restraint(node, AXES[axis], quantity) for axis in axes)


def supports_321(first, along_x, third):
    """Anchor xyz, suppress yz at a second point on x, and z at a third xy point."""
    return dofs(first, (0, 1, 2)) + dofs(along_x, (1, 2)) + dofs(third, (2,))


def bars(pairs, area=8e-4):
    return tuple(Element(i, i, pair, area) for i, pair in enumerate(pairs, 1))


def archive_table(case_id, name):
    folder = ARCHIVE / f"case_{case_id:06d}"
    return np.atleast_1d(np.genfromtxt(folder / name, names=True, encoding="ascii"))


def plane_embedding():
    nodes = archive_table(1, "node_response.txt")
    sections = archive_table(1, "element_response.txt")
    moved = archive_table(7, "element_response.txt")
    if not np.array_equal(nodes[["node_id", "x", "z", "load_fx", "load_fz"]],
                          archive_table(7, "node_response.txt")[["node_id", "x", "z", "load_fx", "load_fz"]]):
        raise ValueError("Archived planar cases 1 and 7 are not paired")
    points = {int(row["node_id"]): (float(row["x"]), 0.0, float(row["z"])) for row in nodes}
    elements = tuple(Element(int(row["element_id"]), int(row["element_id"]),
                             (int(row["node_i"]), int(row["node_j"])),
                             float(row["area"]), float(row["E"])) for row in sections)
    restraints = tuple(Restraint(int(row["node_id"]), axis) for row in nodes
                       for name, axis in zip(("bc_ux", "bc_uy", "bc_uz"), AXES) if row[name] == 1)
    actions = tuple(NodalLoad(int(row["node_id"]), (float(row["load_fx"]), 0.0, float(row["load_fz"])))
                    for row in nodes if row["load_fx"] or row["load_fz"])
    ratios = {int(row["element_id"]): float(row["damage_ratio"]) for row in moved if row["damage_ratio"]}
    if len(ratios) != 1 or any(row["damage_type"] not in (0, 1) for row in moved):
        raise ValueError("The selected damaged planar regression must use section loss")
    model = Model("plane", "planar_embedding", points, elements, restraints, (LoadCase("archive", actions),), 8)
    return (Case("plane_healthy", model, archive_id=1),
            Case("plane_damaged", model, ratios, "plane_healthy", 7))


def tetrahedron(redundant=False):
    nodes = {11: (0.0, 0.0, 0.0), 14: (1.8, 0.0, 0.0),
             17: (0.25, 1.55, 0.0), 23: (0.40, 0.45, 1.35)}
    if redundant:
        nodes[36] = (0.58, 0.32, -1.13)
    name = "redundant_cell" if redundant else "tetrahedron"
    forces = (NodalLoad(23, (120.0, -180.0, -800.0)),)
    if redundant:
        forces += (NodalLoad(36, (61.0, 49.0, 150.0)),)
    model = Model(name, "axial_benchmark", nodes, bars(combinations(nodes, 2)),
                  supports_321(11, 14, 17), (LoadCase("eccentric", forces),), 6 if not redundant else 8)
    return Case(name, model)


def space_truss():
    # Each bay is a triangulated box. Shared cross sections connect the bays.
    corners = ((0.0, 0.0), (1.45, 0.0), (1.45, 1.06), (0.0, 1.06))
    stations = (0.0, 1.67, 3.41, 5.14)
    points = {(bay, i): (100 + 4 * bay + i) for bay in range(4) for i in range(4)}
    nodes = {key: (stations[bay], *corners[i]) for (bay, i), key in points.items()}
    edges = []
    roles = []

    def add(a, b, role):
        edges.append((points[a], points[b]))
        roles.append(role)

    for bay in range(4):
        for i in range(4):
            add((bay, i), (bay, (i + 1) % 4), "cross_frame")
        add((bay, 0), (bay, 2), "cross_brace")
    for bay in range(3):
        for i in range(4):
            add((bay, i), (bay + 1, i), "longitudinal_chord")
            add((bay, i), (bay + 1, (i + 1) % 4), "side_brace")
    bottom = supports_321(points[0, 0], points[3, 0], points[0, 1])
    loads = (
        LoadCase("vertical", (NodalLoad(points[1, 2], (0.0, 0.0, -1400.0)),
                              NodalLoad(points[2, 3], (0.0, 0.0, -650.0)))),
        LoadCase("lateral", (NodalLoad(points[2, 2], (65.0, 720.0, 0.0)),)),
    )
    model = Model("space_truss", "space_truss", nodes, bars(edges), bottom, loads, 8,
                  dict(enumerate(roles, 1)))
    damage = next(i for i, role in enumerate(roles, 1) if role == "side_brace")
    return Case("truss_healthy", model), Case("truss_damaged", model, {damage: 0.20}, "truss_healthy")


def space_grid():
    # Offset bottom grid with pyramidal webs, plus in-layer diagonals.
    rows, cols = 4, 4
    dx, dy = 1.30, 1.55
    height = 0.94
    top = {(i, j): 201 + i * cols + j for i in range(rows) for j in range(cols)}
    bottom = {(i, j): 401 + i * (cols - 1) + j for i in range(rows - 1) for j in range(cols - 1)}
    nodes = {node: (i * dx, j * dy, height) for (i, j), node in top.items()}
    nodes.update({node: ((i + .5) * dx, (j + .5) * dy, 0.0) for (i, j), node in bottom.items()})
    edges = []
    roles = []

    def add(n1, n2, role):
        edges.append((n1, n2))
        roles.append(role)

    for layer, name in ((top, "upper_chord"), (bottom, "lower_chord")):
        for (i, j), node in layer.items():
            for offset in ((1, 0), (0, 1), (1, 1)):
                neighbor = (i + offset[0], j + offset[1])
                if neighbor in layer:
                    add(node, layer[neighbor], name)
    for (i, j), node in bottom.items():
        for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
            add(node, top[i + di, j + dj], "web")
    restraints = supports_321(top[0, 0], top[3, 0], top[0, 3]) + dofs(top[3, 3], (2,))
    loads = (
        LoadCase("vertical", (NodalLoad(top[1, 1], (0.0, 0.0, -980.0)),
                              NodalLoad(top[2, 2], (0.0, 0.0, -1275.0)))),
        LoadCase("oblique", (NodalLoad(top[2, 1], (260.0, -320.0, -450.0)),)),
    )
    model = Model("space_grid", "double_layer_grid", nodes, bars(edges), restraints, loads, 8,
                  dict(enumerate(roles, 1)))
    damage = next(element.member_id for element in model.elements
                  if set(element.nodes) == {bottom[1, 1], top[1, 1]})
    return Case("grid_healthy", model), Case("grid_damaged", model, {damage: 0.25}, "grid_healthy")


def mixed_frame():
    # A cantilever with a spatial axial brace at its tip, one physical beam split into two elements.
    nodes = {31: (0.0, 0.0, 0.0), 34: (1.20, 0.0, 0.0), 37: (2.40, 0.0, 0.0),
             49: (0.70, 0.85, -1.22)}
    area = 0.075 * 0.060
    g = E_STEEL / (2 * (1 + NU_STEEL))
    section = BeamSection(0.075 * 0.060**3 / 12, 0.060 * 0.075**3 / 12,
                          2.85e-6, (5/6) * g * area, (5/6) * g * area)
    elements = (Element(81, 700, (31, 34), area, beam=section, orientation=AXES[2]),
                Element(82, 700, (34, 37), area, beam=section, orientation=AXES[2]),
                Element(93, 705, (37, 49), 7.5e-4))
    fixed = dofs(31, (0, 1, 2)) + dofs(31, (0, 1, 2), "rotation") + dofs(49, (0, 1, 2))
    loads = (LoadCase("tip_force", (NodalLoad(37, (500.0, 120.0, -190.0)),)),
             LoadCase("tip_moment", (NodalLoad(37, (0.0, 0.0, 0.0), (7.0, 42.0, -50.0)),)))
    model = Model("beam_bar", "mixed_beam_bar", nodes, elements, fixed, loads, 8,
                  {700: "cantilever_beam", 705: "spatial_brace"})
    return Case("mixed_healthy", model), Case("mixed_damaged", model, {705: 0.20}, "mixed_healthy")


def refine_beams(case, subdivisions):
    """Refine solver elements and retain the original physical member and load IDs."""
    model = case.model
    nodes = dict(model.nodes)
    elements = []
    next_node = max(nodes) + 1
    next_element = max(element.id for element in model.elements) + 1
    for element in model.elements:
        if not element.beam:
            elements.append(element)
            continue
        start, stop = element.nodes
        previous = start
        for i in range(1, subdivisions + 1):
            following = stop
            if i < subdivisions:
                following = next_node
                next_node += 1
                nodes[following] = tuple(np.asarray(nodes[start]) +
                                         np.subtract(nodes[stop], nodes[start]) * i / subdivisions)
            elements.append(replace(element, id=next_element, nodes=(previous, following)))
            previous = following
            next_element += 1
    return replace(case, id=case.id.replace("mixed_", "mixed_refined_"),
                   healthy_reference="mixed_refined_healthy" if case.healthy_reference else None,
                   model=replace(model, nodes=nodes, elements=tuple(elements)))


def transform_model(model, rotation, translation):
    """Passive frame transform restricted to proper rotations for this benchmark."""
    def vector(value):
        return tuple(map(float, rotation @ value))

    return replace(
        model,
        nodes={id_: tuple(np.asarray(vector(xyz)) + translation) for id_, xyz in model.nodes.items()},
        elements=tuple(replace(element, orientation=vector(element.orientation))
                       if element.orientation else element for element in model.elements),
        restraints=tuple(replace(restraint, axis=vector(restraint.axis)) for restraint in model.restraints),
        loads=tuple(replace(load, actions=tuple(
            replace(action, force=vector(action.force), moment=vector(action.moment)) for action in load.actions
        )) for load in model.loads),
    )


def benchmark_cases():
    return (*plane_embedding(), tetrahedron(), tetrahedron(redundant=True),
            *space_truss(), *space_grid(), *mixed_frame())
