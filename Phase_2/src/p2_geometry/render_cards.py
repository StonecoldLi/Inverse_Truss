"""Deterministic P2.1-A sampling and human-review figures."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..p2_schema.gate_guard import VERSION

CARD_ORDER = ("F1", "C1", "C2")
ROLES = {
    "upper_chord": ("#163d70", "Upper chord"),
    "lower_chord": ("#87622e", "Lower chord"),
    "web": ("#6d8093", "Web"),
}
LAYER_NAMES = {"upper": "Upper", "lower": "Lower"}
AUDIT_COLORS = {"boundary": "#006d69", "interior": "#a33868"}
SUPPORT_COLOR = "#9a4112"
NODE_COLOR = "#192935"


def _state_hash(generator):
    state = json.dumps(generator.bit_generator.state, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(state.encode("ascii")).hexdigest().upper()


def select_audit_nodes(node_grid, card_index):
    """Draw one ordered sample in each upper-node stratum using the locked stream."""

    if card_index not in range(len(CARD_ORDER)):
        raise ValueError("card_index_outside_frozen_order")
    upper = sorted((node for node in node_grid if node["layer"] == "upper"),
                   key=lambda node: (node["i"], node["j"]))
    if (len(upper) != 42 or len({n["id"] for n in upper}) != 42
            or {(n["i"], n["j"]) for n in upper} != {(i, j) for i in range(7) for j in range(6)}):
        raise ValueError("audit_upper_lattice_mismatch")
    strata = {"boundary": [], "interior": []}
    for node in upper:
        boundary = node["i"] in (0, 6) or node["j"] in (0, 5)
        strata["boundary" if boundary else "interior"].append(node)
    if tuple(map(len, strata.values())) != (22, 20):
        raise ValueError("audit_strata_mismatch")

    key = (21, 3, card_index, 1)
    seed = np.random.SeedSequence(20261213, spawn_key=key)
    generator = np.random.Generator(np.random.PCG64(seed))
    initial = _state_hash(generator)
    draws = []
    for position, nodes in strata.items():
        positions = generator.choice(len(nodes), size=3, replace=False)
        rank_offset = len(draws)
        draws.extend({"node_id": str(nodes[index]["id"]), "position": position,
                      "stratum_rank": stratum_rank, "rank": rank_offset + stratum_rank,
                      "candidate_ordinal_zero_based": int(index)}
                     for stratum_rank, index in enumerate(positions, 1))
    if len({draw["node_id"] for draw in draws}) != 6:
        raise ValueError("audit_draw_duplicates")
    stream = {
        "card": CARD_ORDER[card_index], "purpose": "manual_upper_node_review",
        "entropy": 20261213, "spawn_key": list(key), "bit_generator": "PCG64",
        "derived_uint32": int(seed.generate_state(1)[0]), "initial_state_sha256": initial,
        "terminal_state_sha256": _state_hash(generator),
        "candidate_counts": {label: len(nodes) for label, nodes in strata.items()},
        "candidate_ids_in_order": {label: [str(n["id"]) for n in nodes] for label, nodes in strata.items()},
        "draw_order": ["boundary", "interior"],
    }
    return draws, stream


def _artifact(run, path):
    raw = path.read_bytes()
    return {"path": path.relative_to(run).as_posix(), "sha256": hashlib.sha256(raw).hexdigest().upper(),
            "bytes": len(raw)}


def _card_payload(run, filename, card_index):
    path = Path(filename)
    path = (path if path.is_absolute() else run / path).resolve()
    if not path.is_relative_to(run):
        raise ValueError("geometry_outside_review_run")
    source = _artifact(run, path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data["card_index"] != card_index or data["name"] != CARD_ORDER[card_index]:
        raise ValueError("geometry_card_mismatch")
    layer = data["l1"]
    coords = {str(key): tuple(map(float, xyz))
              for key, xyz in zip(layer["node_ids"], layer["xyz_m"], strict=True)}
    if len(coords) != 72 or np.asarray(list(coords.values())).shape != (72, 3):
        raise ValueError("review_coordinate_shape")
    if not np.isfinite(list(coords.values())).all():
        raise ValueError("review_nonfinite_coordinate")
    members = {str(rod["id"]): (str(rod["ends"][0]), str(rod["ends"][1]), rod["role"])
               for rod in layer["members"]}
    if len(members) != 240:
        raise ValueError("review_member_count")
    grid = {str(node["id"]): node for node in data["node_grid"]}
    if grid.keys() != coords.keys():
        raise ValueError("review_node_grid_mismatch")
    supports = {str(item["node_id"]): tuple(item["dofs"]) for item in data["reference_case"]["supports"]}
    if len(supports) != 4 or any(dofs != ("X", "Y", "Z") for dofs in supports.values()):
        raise ValueError("review_support_direction_mismatch")
    return data, source, coords, members, grid, supports


def _segments(coords, members, role, dimensions):
    return [[tuple(coords[node][axis] for axis in dimensions) for node in (left, right)]
            for left, right, current in members.values() if current == role]


def _extent(axis, points, dimensions):
    values = np.asarray(points, dtype=float)
    lo, hi = values[:, dimensions].min(axis=0), values[:, dimensions].max(axis=0)
    pad = np.maximum((hi - lo) * 0.11, 0.24)
    limits = list(zip(lo - pad, hi + pad))
    axis.set_xlim(*limits[0])
    axis.set_ylim(*limits[1])
    if len(dimensions) == 3:
        axis.set_zlim(*limits[2])
        axis.set_box_aspect(np.maximum(hi - lo, 1.0))
    else:
        axis.set_aspect("equal", adjustable="box")


def _support_marker(axis, position, dimensions):
    coords = [position[index] for index in dimensions]
    depth = {"depthshade": False} if len(dimensions) == 3 else {}
    axis.scatter(*coords, marker="^", s=48, c=SUPPORT_COLOR, edgecolors="white",
                 linewidths=0.7, zorder=8, **depth)


def _draw(axis, coords, members, supports, dimensions, draws=(), *, local=False, label_draws=True):
    from matplotlib.collections import LineCollection
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    three_d = len(dimensions) == 3
    for role, (color, _) in ROLES.items():
        lines = _segments(coords, members, role, dimensions)
        if not lines:
            continue
        width = 2.0 if local else (0.82 if role != "web" else 0.62)
        opacity = 0.93 if local else (0.82 if role != "web" else 0.48)
        collection_type = Line3DCollection if three_d else LineCollection
        collection = collection_type(lines, linewidths=width, colors=color, alpha=opacity)
        axis.add_collection3d(collection) if three_d else axis.add_collection(collection)

    used = set(node for ends in members.values() for node in ends[:2])
    points = list(coords.values())
    for node in sorted(used.intersection(supports), key=int):
        _support_marker(axis, coords[node], dimensions)
        if local:
            location = [coords[node][d] for d in dimensions]
            axis.text(*location, "  XYZ", color=SUPPORT_COLOR, fontsize=7, zorder=9)
    if local:
        filtered = sorted(used.difference(supports), key=int)
        for node in filtered:
            location = [coords[node][d] for d in dimensions]
            kwargs = {"depthshade": False} if three_d else {}
            axis.scatter(*location, s=19, c=NODE_COLOR, edgecolors="white", linewidths=0.35,
                         zorder=6, **kwargs)
    for draw in draws:
        label = draw["node_id"]
        location = [coords[label][d] for d in dimensions]
        color = AUDIT_COLORS[draw["position"]]
        kwargs = {"depthshade": False} if three_d else {}
        axis.scatter(*location, s=72 if local else 32, c=color, edgecolors="white",
                     linewidths=0.8, zorder=10, **kwargs)
        if label_draws and not three_d:
            axis.annotate(label, location, xytext=(5, 4), textcoords="offset points",
                          color=color, fontsize=9 if local else 8.5, fontweight="bold", zorder=11)
    axis.grid(True, linewidth=0.45, alpha=0.3)
    for dim, setter in zip(dimensions, (axis.set_xlabel, axis.set_ylabel, axis.set_zlabel) if three_d
                           else (axis.set_xlabel, axis.set_ylabel), strict=True):
        setter("XYZ"[dim] + " [m]", fontsize=9)
    axis.tick_params(labelsize=8)
    _extent(axis, points, dimensions)
    if three_d:
        axis.view_init(elev=29, azim=-57)


def _legend(fig, review_markers=True, *, y=0.025):
    from matplotlib.lines import Line2D

    handles = [Line2D([0], [0], color=color, linewidth=2, label=label) for color, label in ROLES.values()]
    handles.append(Line2D([0], [0], linestyle="none", marker="^", color=SUPPORT_COLOR,
                          markersize=7, label="Support locks X, Y, Z"))
    if review_markers:
        for position, color in AUDIT_COLORS.items():
            handles.append(Line2D([0], [0], linestyle="none", marker="o", color=color,
                                  markersize=6, label=f"Audit {position}"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=3,
               frameon=False, fontsize=9)


def _incident(node, rods):
    return {member_id: rod for member_id, rod in rods.items() if node in rod[:2]}


def _local_coords(incident, coords):
    nodes = {node for rod in incident.values() for node in rod[:2]}
    return {node: coords[node] for node in sorted(nodes, key=int)}


def _save(fig, run, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.resolve().is_relative_to(run):
        raise ValueError("figure_outside_review_run")
    canvas = FigureCanvasAgg(fig)
    with path.open("xb") as handle:
        canvas.print_png(handle, metadata={"Software": "P2-PILOT-V1.2 card review"})
    fig.clear()
    return _artifact(run, path)


def _overview(run, card, coords, members, supports, draws, directory, geometry_id):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12.3, 8.4), dpi=160, facecolor="white")
    fig.suptitle(f"{card}  |  Standard 6 × 5 geometry card", x=0.06, ha="left", y=0.963,
                 fontweight="bold", fontsize=18, color=NODE_COLOR)
    fig.text(0.06, 0.91, f"{VERSION}  /  {run.name}     ·     72 nodes / 240 members",
             color="#485a69", size=9.8)
    layout = fig.add_gridspec(2, 2, left=0.08, right=0.95, top=0.845, bottom=0.14,
                             hspace=0.36, wspace=0.32)
    ax = fig.add_subplot(layout[0, 0])
    _draw(ax, coords, members, supports, (0, 1), draws)
    ax.set_title("Top · XY", fontsize=10, loc="left", fontweight="bold")
    ax = fig.add_subplot(layout[0, 1])
    _draw(ax, coords, members, supports, (1, 2), draws, label_draws=False)
    ax.set_title("Side · YZ, looking along X", fontsize=10, loc="left", fontweight="bold")
    ax = fig.add_subplot(layout[1, 0], projection="3d")
    _draw(ax, coords, members, supports, (0, 1, 2), draws, label_draws=False)
    ax.set_title("Axonometric", fontsize=10, loc="left", fontweight="bold")
    ax = fig.add_subplot(layout[1, 1], projection="3d")
    sample = draws[0]
    incident = _incident(sample["node_id"], members)
    _draw(ax, _local_coords(incident, coords), incident, supports, (0, 1, 2), (sample,), local=True)
    ax.set_title(f"Local · incident rods of upper node {sample['node_id']}", fontsize=10,
                 loc="left", fontweight="bold")
    _legend(fig, y=0.035)
    path = directory / "four_views.png"
    return {"card": card, "figure_id": f"{card}-overview", "geometry_id": geometry_id,
            "kind": "four_views", **_save(fig, run, path)}


def _local_figure(run, card, draw, coords, incident, grid, supports, directory):
    from matplotlib.figure import Figure

    node = draw["node_id"]
    x, y, z = coords[node]
    geometry = _local_coords(incident, coords)
    fig = Figure(figsize=(11.6, 6.5), dpi=145, facecolor="white")
    fig.suptitle(f"{card}  |  Upper node {node} · {draw['position']}",
                 x=0.06, y=0.961, ha="left", fontsize=18, fontweight="bold", color=NODE_COLOR)
    fig.text(0.06, 0.898, f"{VERSION}  /  {run.name}     ·     audit {draw['rank']} of 6",
             color="#485a69", fontsize=9.5)
    fig.text(0.06, 0.850, f"X {x:.9f} m     Y {y:.9f} m     Z {z:.9f} m",
             color=NODE_COLOR, fontsize=10.5)
    layout = fig.add_gridspec(2, 2, width_ratios=(1.1, 1.4), left=0.075, right=0.95,
                             top=0.79, bottom=0.17, hspace=0.46, wspace=0.19)
    ax = fig.add_subplot(layout[0, 0])
    _draw(ax, geometry, incident, supports, (0, 1), (draw,), local=True)
    ax.set_title("XY · neighboring node IDs", fontsize=9, loc="left", fontweight="bold")
    for other, location in geometry.items():
        if other != node:
            ax.annotate(other, location[:2], xytext=(4, -8 if other in supports else 4),
                        textcoords="offset points", fontsize=7, color=NODE_COLOR)
    ax = fig.add_subplot(layout[1, 0], projection="3d")
    _draw(ax, geometry, incident, supports, (0, 1, 2), (draw,), local=True)
    ax.set_title("Axonometric · selected node and incident rods", fontsize=9, loc="left",
                 fontweight="bold")
    ax = fig.add_subplot(layout[:, 1])
    ax.set_axis_off()
    ax.text(0, 0.95, "Incident members", transform=ax.transAxes, color=NODE_COLOR,
            fontweight="bold", fontsize=11)
    lock = ", ".join(supports.get(node, ())) or "free"
    ax.text(0, 0.875, f"Upper grid ({grid[node]['i']}, {grid[node]['j']})   |   DOFs {lock}",
            transform=ax.transAxes, color="#485a69", fontsize=9)
    labels = []
    for rod_id, (left, right, role) in incident.items():
        other = right if left == node else left
        labels.append([rod_id, ROLES[role][1], f"{other}  ·  {LAYER_NAMES[grid[other]['layer']]}"])
    table = ax.table(cellText=labels, colLabels=["Rod ID", "Role", "Other node / layer"],
                     bbox=(0, 0.03, 1, 0.75), colLoc="left", cellLoc="left",
                     colWidths=(0.19, 0.38, 0.43))
    table.auto_set_font_size(False)
    table.set_fontsize(8.35)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e8eff6" if row == 0 else ("#f4f7fa" if row % 2 else "white"))
        if row == 0:
            cell.set_text_props(weight="bold", color=NODE_COLOR)
        elif col == 1:
            cell.set_text_props(color=ROLES[incident[labels[row - 1][0]][2]][0])
    _legend(fig, y=0.04)
    path = directory / f"audit_node_{node.zfill(2)}.png"
    return {"figure_id": f"{card}-node-{node}", **_save(fig, run, path)}


def render_review_packet(run, cards):
    """Render only the frozen draws against byte-addressed geometry already exported."""

    run = Path(run).resolve(strict=True)
    if set(cards) != set(CARD_ORDER):
        raise ValueError("review_card_set_mismatch")
    config = run / "plot_config"
    config.mkdir(exist_ok=False)
    os.environ["MPLCONFIGDIR"] = str(config)
    rows, streams, figures = [], [], []
    for card_index, card in enumerate(CARD_ORDER):
        payload, source, coords, members, grid, supports = _card_payload(run, cards[card], card_index)
        geometry_id = payload["l1"]["geometry_id"]
        draws, stream = select_audit_nodes(payload["node_grid"], card_index)
        streams.append(stream)
        directory = run / "cards" / card
        overview = _overview(run, card, coords, members, supports, draws, directory, geometry_id)
        figures.append(overview)
        for draw in draws:
            node = draw["node_id"]
            incident = _incident(node, members)
            figure = _local_figure(run, card, draw, coords, incident, grid, supports, directory)
            figures.append({"card": card, "node_id": node, "geometry_id": geometry_id,
                            "kind": "audit_node", **figure})
            rows.append(dict(draw, card=card, layer=grid[node]["layer"], xyz_m=list(coords[node]),
                             incident_member_ids=list(incident), geometry_id=geometry_id,
                             figure_id=figure["figure_id"], png_path=figure["path"],
                             png_sha256=figure["sha256"], geometry_path=source["path"],
                             geometry_sha256=source["sha256"], overview_png_path=overview["path"],
                             overview_png_sha256=overview["sha256"], support_dofs=list(supports.get(node, ()))))
    if (len(rows) != 18 or len({(row["card"], row["node_id"]) for row in rows}) != 18
            or len({stream["initial_state_sha256"] for stream in streams}) != len(CARD_ORDER)):
        raise ValueError("review_sample_or_stream_mismatch")
    with (run / "manual_selection.csv").open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                          for key, value in row.items()} for row in rows)
    return {"rows": rows, "streams": streams, "figures": figures}


def _selection_fixture():
    upper = [{"id": str(i * 6 + j + 1), "layer": "upper", "i": i, "j": j}
             for i in range(7) for j in range(6)]
    lower = [{"id": str(43 + i * 5 + j), "layer": "lower", "i": i, "j": j}
             for i in range(6) for j in range(5)]
    grid = upper + lower
    snapshots = [select_audit_nodes(grid, index) for index in range(3)]
    reordered = [select_audit_nodes(list(reversed(grid)), index) for index in range(3)]
    denominator = [sum(row["position"] == stratum for row in rows)
                   for rows, _ in snapshots for stratum in ("boundary", "interior")]
    assert denominator == [3] * 6 and snapshots == reordered
    assert len({stream["initial_state_sha256"] for _, stream in snapshots}) == 3
    expected = "18 distinct card/node pairs under table order; drawing invariant to node rows"
    return {"expected": expected, "actual": expected, "passed": True,
            "candidate_counts": [22, 20], "draws_across_cards": denominator,
            "selected_ids": [[row["node_id"] for row in rows] for rows, _ in snapshots]}


def fixture_cases():
    return {"B-RENDER-DRAWS": _selection_fixture}
