"""Offline P2.1-B atlas. All projections and labels use the exported IDs and coordinates."""

from functools import lru_cache
from hashlib import sha256
from html import escape
from io import BytesIO
from math import cos, isfinite, radians, sin
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..p2_schema.gate_guard import VERSION


FAMILY = {"F1": "平板网架", "C1": "柱面网架", "C2": "球面矩形裁片"}
CATEGORY = {"regular": "常规", "aspect": "长宽比", "thickness": "厚度", "boundary": "合成边界"}
USE = {"T": "拟合", "V": "验证", "B": "边界诊断", "R": "规模与资源诊断"}
ROLES = {"web": ("#8FA7B7", "腹杆"), "lower_chord": ("#C35B22", "下弦"), "upper_chord": ("#174D78", "上弦")}
NAVY, INK, MUTED = "#102B42", "#14334A", "#4A6475"
SEA, AMBER, ROSE, ALERT = "#007566", "#F3BA4E", "#B63364", "#B44421"
WHITE, GREY, GRID = "#FFFFFF", "#EFF4F6", "#D6E1E6"
LOCKS = {"XYZ": "#A52B47", "YZ": "#006C62", "Z": "#674D9D"}
FONT_DIR = Path("C:/Windows/Fonts")
SS = 2
AXON = (1240, 470, 2320, 882)
MAX_BYTES = 3_000_000


@lru_cache(maxsize=64)
def _font(size, weight):
    return ImageFont.truetype(str(FONT_DIR / ("msyhbd.ttc" if weight else "msyh.ttc")), size * SS)


def _point(x, y):
    return round(x * SS), round(y * SS)


def _under(run, name):
    base = Path(run).resolve(strict=True)
    path = base / name
    if not path.resolve().is_relative_to(base) or not path.resolve().is_relative_to(base / "atlas"):
        raise ValueError("atlas_path_outside_run")
    return path


def _write(run, name, raw):
    path = _under(run, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)
    return sha256(raw).hexdigest().upper()


class Board:
    def __init__(self, w=2400, h=1720):
        self.size = w, h
        self.image = Image.new("RGB", _point(w, h), GREY)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, value, size=24, color=INK, weight=False, anchor="lm", limit=None):
        value = str(value)
        font = _font(size, weight)
        if limit:
            while size > 16 and self.draw.textlength(value, font) > limit * SS:
                size -= 1
                font = _font(size, weight)
        self.draw.text(_point(x, y), value, color, font=font, anchor=anchor)

    def box(self, bounds, fill, radius=0):
        self.draw.rounded_rectangle(tuple(round(v * SS) for v in bounds), radius=radius * SS, fill=fill)

    def line(self, start, end, color=GRID, width=1):
        self.draw.line((_point(*start), _point(*end)), fill=color, width=max(1, round(width * SS)))

    def circle(self, x, y, radius, fill=None, line=None, width=1):
        self.draw.ellipse((_point(x - radius, y - radius), _point(x + radius, y + radius)),
                          fill=fill, outline=line, width=round(width * SS))

    def lock(self, x, y, axes, r=8):
        color = LOCKS[axes]
        if axes == "YZ":
            self.box((x-r, y-r, x+r, y+r), color)
        elif axes == "Z":
            self.draw.polygon([_point(x, y-r), _point(x+r, y), _point(x, y+r), _point(x-r, y)], color)
        else:
            self.draw.polygon([_point(x, y-r-2), _point(x-r-2, y+r), _point(x+r+2, y+r)], color)
        self.circle(x, y+1, 2.5, WHITE)

    def save(self, run, path):
        image = self.image.resize(self.size, Image.Resampling.LANCZOS)
        self.image.close()
        result = BytesIO()
        image.save(result, format="PNG", compress_level=5)
        if result.tell() > MAX_BYTES:
            result = BytesIO()
            image.quantize(256, method=Image.Quantize.FASTOCTREE).save(result, format="PNG")
        image.close()
        if result.tell() > MAX_BYTES:
            raise ValueError("atlas_png_size_exceeded")
        return _write(run, path, result.getvalue())


def _number(value, decimals=3, unit=""):
    if value is None or value == "":
        return "未测"
    if not isfinite(float(value)):
        raise ValueError("nonfinite_atlas_metric")
    return f"{float(value):.{decimals}f}{unit}"


def _project(xyz, view, rect):
    if view == "axon":
        a, b = radians(29), radians(21)
        matrix = np.array([[cos(a), -sin(a), 0], [sin(a)*sin(b), cos(a)*sin(b), cos(b)]])
        pts = xyz @ matrix.T
    else:
        pts = xyz[:, [0, 1] if view == "xy" else [1, 2]]
    left, top, right, bottom = rect
    low, high = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(high - low, 1e-12)
    factor = min((right-left)/span[0], (bottom-top)/span[1])
    return (pts - (low + high) * 0.5) * [factor, -factor] + [(left+right)/2, (top+bottom)/2]


def _top(board, run, candidate, seat, metrics):
    family, category = seat["family"], seat["category"]
    board.box((0, 0, 2400, 166), NAVY)
    board.box((0, 0, 16, 166), AMBER)
    board.text(56, 42, f"{VERSION}   /   P2.1-B    ·    几何复核    /    {run.name}", 23, "#C5DEE7")
    title = f"{seat['seat_id'][-2:]}    {family}  {FAMILY[family]}    /    {seat['scale']}    /    {CATEGORY[category]}"
    board.text(54, 110, title, 47, WHITE, True)
    board.text(2346, 43, f"{candidate}     ·     {seat['role']}   {USE[seat['role']]}", 24, WHITE, anchor="rm")
    state = "技术接收" if metrics.get("accepted") else "拒收"
    board.text(2346, 110, ("★  九格抽核      " if seat["star"] else "") + state, 31, AMBER, True, "rm")
    board.box((0, 166, 2400, 316), WHITE)
    depth = tuple(metrics.get(k, "–") for k in ("min_depth_i", "min_depth_j", "min_depth_face"))
    rods = tuple(metrics.get(k, "–") for k in ("min_margin_member_a", "min_margin_member_b"))
    fields = [
        (52, "网格规模", f"{seat['m']} × {seat['n']}",
         f"{metrics.get('nodes','–')} 节点    {metrics.get('members','–')} 杆"),
        (421, "格距 a", _number(metrics.get("a_m"), 6, " m"), "平面双向等距"),
        (854, "最小夹角", _number(metrics.get("min_angle_deg"), 5, "°"),
         f"节点 {metrics.get('min_angle_node_id','–')}    /    硬筛 30°"),
        (1285, "最小法向锥深", _number(metrics.get("min_normal_depth_m"), 6, " m"),
         f"格 ({depth[0]}, {depth[1]})    /    面 {depth[2]}"),
        (1770, "最小净距余量", _number(metrics.get("min_clearance_margin_m"), 6, " m"),
         f"杆 {rods[0]} 与 {rods[1]}    /    已扣 1 mm"),
    ]
    for x, caption, value, note in fields:
        board.text(x, 199, caption, 22, MUTED)
        board.text(x, 245, value, 35, INK, True)
        board.text(x, 287, note, 21, MUTED, limit=456)
        if x != 52:
            board.line((x-38, 191), (x-38, 291), width=2)


def _panel(board, rect, index, title, note):
    left, top, right, _ = rect
    board.box(rect, WHITE, 16)
    board.text(left+30, top+41, f"{index:02d}", 24, SEA, True)
    board.text(left+90, top+41, title, 29, INK, True)
    board.text(right-26, top+41, note, 21, MUTED, anchor="rm", limit=right-left-434)
    board.line((left+28, top+80), (right-28, top+80))


def _geometry(record, seat, rng):
    l1 = record["l1"]
    ids = list(map(str, l1["node_ids"]))
    xyz = np.asarray(l1["xyz_m"], dtype=float)
    points = {key: i for i, key in enumerate(ids)}
    grid = {str(node["id"]): node for node in record["node_grid"]}
    if len(points) != len(ids) or points.keys() != grid.keys() or xyz.shape != (len(ids), 3) or not np.isfinite(xyz).all():
        raise ValueError("atlas_coordinate_binding")
    supports = {str(item["node_id"]): "".join(axis for axis in "XYZ" if axis in item["dofs"])
                for item in record["supports"]}
    if not set(supports.values()) <= LOCKS.keys() or not supports.keys() <= points.keys():
        raise ValueError("atlas_support_binding")
    members = sorted(l1["members"], key=lambda r: int(r["id"]))
    edges = {role: [] for role in ROLES}
    choices = sorted((key for key, node in grid.items() if node["layer"] == "upper"
                      and 0 < node["i"] < seat["m"] and 0 < node["j"] < seat["n"]), key=int)
    if len(choices) != (seat["m"] - 1) * (seat["n"] - 1):
        raise ValueError("atlas_review_stratum")
    ordinal = int(rng.integers(len(choices)))
    chosen = choices[ordinal]
    local = []
    for row in members:
        left, right = map(str, row["ends"])
        role = row["role"]
        edges[role].append((points[left], points[right]))
        if chosen in (left, right):
            local.append((str(row["id"]), role, right if chosen == left else left))
    if not 0 < len(local) <= 8:
        raise ValueError("atlas_local_degree")
    return xyz, points, grid, supports, edges, chosen, ordinal, local


def _network(board, projected, edges, view):
    xy = [_point(x, y) for x, y in projected]
    large = len(xy) > 450
    for role, pairs in edges.items():
        if role == "web":
            color = "#BCCDD4" if large else "#A4B9C6"
            width = 1 if large else 1.5
        else:
            width = 1.6 if large else 2.3
            color = ROLES[role][0]
        for a, b in pairs:
            if xy[a] != xy[b]:
                board.draw.line((xy[a], xy[b]), fill=color, width=round(width * SS))
    if view == "xy" and not large:
        for x, y in projected:
            board.circle(x, y, 2.8, NAVY)


def _local_detail(board, chosen, local, grid, lookup, xyz):
    row = grid[chosen]
    x, y, z = xyz[lookup[chosen]]
    _panel(board, (1208, 1004, 2360, 1592), 4, f"局部  /  节点 {chosen}",
           f"上层  ({row['i']}, {row['j']})     ·     {len(local)} 根入射杆")
    values = [lookup[chosen], *(lookup[tip] for _, _, tip in local)]
    xy = _project(xyz[values], "xy", (1307, 1161, 1631, 1485))
    center = xy[0]
    for point, (_, role, _) in zip(xy[1:], local, strict=True):
        board.line(center, point, ROLES[role][0], 5)
    for point, (_, role, node) in zip(xy[1:], local, strict=True):
        dx, dy = point - center
        board.circle(*point, 8, ROLES[role][0], WHITE, 2)
        anchor = "mm" if abs(dx) < 0.5 else ("lm" if dx > 0 else "rm")
        board.text(point[0]+np.sign(dx)*12, point[1]+np.sign(dy)*23, node, 21, INK, True, anchor)
    board.circle(*center, 12, SEA, WHITE, 2)
    board.text(1732, 1122, "杆号", 21, MUTED)
    board.text(1884, 1122, "杆类", 21, MUTED)
    board.text(2066, 1122, "对端点号  /  层别", 21, MUTED)
    for rank, (rod, role, node) in enumerate(local):
        yy = 1170 + 45 * rank
        if not rank % 2:
            board.box((1710, yy-21, 2324, yy+21), GREY, 5)
        board.text(1732, yy, rod, 22, INK, True)
        board.line((1885, yy), (1909, yy), ROLES[role][0], 5)
        board.text(1925, yy, ROLES[role][1], 21)
        layer = "上层" if grid[node]["layer"] == "upper" else "下层"
        board.text(2066, yy, f"{node}     /     {layer}", 21)
    board.text(1238, 1552, f"XY 局部    ·    点 {chosen}    ( {x:.6f},  {y:.6f},  {z:.6f} ) m", 22, MUTED)


def _full(board, record, seat, metrics, rng):
    xyz, lookup, grid, supports, edges, chosen, ordinal, local = _geometry(record, seat, rng)
    p = record["l1"]["surface"]["parameters"]
    lengths = f"{float(p['Lx_m']):.4f} × {float(p['Ly_m']):.4f} m"
    _panel(board, (40, 342, 1184, 980), 1, "俯视   XY", f"平面跨度    {lengths}")
    plan = _project(xyz, "xy", (102, 465, 1122, 866))
    _network(board, plan, edges, "xy")
    for key, axes in supports.items():
        board.lock(*plan[lookup[key]], axes)
    angle_key = str(metrics.get("min_angle_node_id"))
    if angle_key in lookup:
        board.circle(*plan[lookup[angle_key]], 15, line=ROSE, width=3)
    board.circle(*plan[lookup[chosen]], 20, line=SEA, width=3)
    board.circle(*plan[lookup[chosen]], 6, SEA, WHITE, 1)
    board.text(70, 930, "左下起算  (0, 0)     ·     +X 向右，+Y 向上", 21, MUTED)
    x = 625
    for axes in ("XYZ", "YZ", "Z"):
        count = sum(value == axes for value in supports.values())
        if count:
            board.lock(x, 931, axes, 9)
            board.text(x+21, 930, f"{axes} 锁定 × {count}", 21, INK)
            x += 177

    _panel(board, (1208, 342, 2360, 980), 2, "轴测", "正交投影    ·    三轴等比例")
    _network(board, _project(xyz, "axon", AXON), edges, "axon")
    x = 1250
    for role in ("upper_chord", "lower_chord", "web"):
        color, name = ROLES[role]
        spec = record["sections"][role]
        size = f"Φ{1000*spec['outer_diameter_m']:.0f}×{1000*spec['wall_m']:.0f}"
        board.line((x, 933), (x+35, 933), color, 5)
        board.text(x+50, 932, f"{name}  {len(edges[role])}    {size} mm", 21, INK)
        x += 360

    _panel(board, (40, 1004, 1184, 1592), 3, "侧视   YZ", "沿 X 轴投影    ·    重叠线段不代表空间相交")
    side = _project(xyz, "yz", (110, 1149, 1114, 1444))
    _network(board, side, edges, "yz")
    board.text(71, 1501, f"+Y 向右，+Z 向上      ·      Z 范围   {xyz[:,2].min():.6f} 至 {xyz[:,2].max():.6f} m", 22, MUTED)
    radius = _number(p.get("radius_m"), 5, " m") if seat["family"] != "F1" else "平面"
    board.text(71, 1551, f"半径  {radius}       竖向偏置  {p['vertical_depth_m']:.6f} m       最小竖差  "
               + _number(metrics.get("min_vertical_depth_m"), 6, " m"), 22, INK, limit=1080)
    _local_detail(board, chosen, local, grid, lookup, xyz)
    board.circle(65, 1651, 14, line=SEA, width=3)
    board.circle(65, 1651, 4, SEA)
    board.text(93, 1650, "局部抽点", 23, SEA, True)
    board.circle(280, 1651, 13, line=ROSE, width=3)
    board.text(309, 1650, "最小夹角点", 23, ROSE, True)
    board.text(505, 1650, "轴杆几何复核    /    显示值经舍入，验算采用原始双精度数据", 22, MUTED)
    status = metrics.get("primary_reason") if not metrics.get("accepted") else ""
    footer = status or ("几何 ID    " + record["l1"]["geometry_id"][:24] + "…")
    board.text(2354, 1650, footer, 22, ALERT if status else INK, anchor="rm", limit=960)
    return {"selected_node_id": chosen, "selected_ordinal": ordinal, "node_ids": [chosen, *(v[2] for v in local)],
            "member_ids": [v[0] for v in local], "selection": "one_upper_interior_by_numeric_id"}


def _failed(board, seat, metrics, candidate):
    _panel(board, (40, 342, 1184, 980), 1, "失败定位", "名义格点示意    ·    无可用几何")
    m, n = seat["m"], seat["n"]
    step = min(960/m, 396/n)
    x0, y0 = 610-m*step/2, 675+n*step/2
    for i in range(m+1):
        board.line((x0+i*step, y0), (x0+i*step, y0-n*step), MUTED, 1.5)
    for j in range(n+1):
        board.line((x0, y0-j*step), (x0+m*step, y0-j*step), MUTED, 1.5)
    i, j = metrics.get("min_depth_i"), metrics.get("min_depth_j")
    if i is not None and j is not None:
        board.circle(x0+(int(i)+.5)*step, y0-(int(j)+.5)*step, 15, line=ALERT, width=4)
    board.text(69, 928, f"左下 (0, 0)    /    右上 ({m}, {n})", 23, MUTED)
    _panel(board, (1208, 342, 2360, 980), 2, "未生成有效图形", candidate)
    board.text(1244, 508, metrics.get("primary_reason") or "输入不可用", 32, ALERT, True, limit=1070)
    board.text(1244, 600, str(metrics.get("failure_location") or "详见原始失败记录"), 23, limit=1060)
    board.text(1244, 680, f"网格 {m} × {n}    /    格距  {_number(metrics.get('a_m'), 12)} m", 24)
    board.text(1244, 760, f"支承原型  {seat['family']}    /    {seat['category']}    /    {seat['scale']}", 24)
    board.text(65, 1090, "失败示意仅供定位。原参数、全部判据和伴随错误请查 rejection_ledger.csv。", 30)
    return {"node_ids": [], "member_ids": [], "selected_node_id": "", "selected_ordinal": None,
            "selection": "no_geometry"}


def render(run, candidate, seat, record, metrics, rng):
    """Write one four-view technical plate, or a clearly labelled failure diagram."""
    run = Path(run).resolve(strict=True)
    if not re.fullmatch(r"seat_[0-9]{2}_k(?:0[1-9]|1[0-9]|20)", candidate) or candidate[:-4] != seat["seat_id"]:
        raise ValueError("atlas_candidate_mismatch")
    board = Board()
    _top(board, run, candidate, seat, metrics)
    if record is None:
        if metrics.get("accepted"):
            raise ValueError("atlas_accepted_without_geometry")
        sample = _failed(board, seat, metrics, candidate)
    else:
        if record["seat_id"] != seat["seat_id"] or record["name"] != seat["family"]:
            raise ValueError("atlas_record_mismatch")
        sample = _full(board, record, seat, metrics, rng)
    path = f"atlas/{candidate}.png"
    return {**sample, "png": path, "files": [path], "figure_id": f"C-{candidate}",
            "png_sha256": board.save(run, path)}


def _overview(run, rows):
    """Use each star's accepted attempt, otherwise its latest rejected attempt."""
    selected = {}
    for row in rows:
        if row["star"]:
            key = (row["family"], row["coarse"])
            if key not in selected or not selected[key]["accepted"]:
                selected[key] = row
    b = Board(2360, 1740)
    b.box((0, 0, 2360, 177), NAVY)
    b.box((0, 0, 16, 177), AMBER)
    b.text(57, 52, f"{VERSION}    /    P2.1-B    /    {run.name}", 23, "#C5DEE7")
    b.text(55, 118, "九格抽核    /    三种形态与三个规模组", 45, WHITE, True)
    b.text(2302, 55, "开发样板    ·    几何与支承复核", 25, WHITE, anchor="rm")
    b.text(2302, 118, f"技术接收    {sum(bool(r['accepted']) for r in rows)} / 36 席", 34, AMBER, True, "rm")
    for j, (coarse, title) in enumerate((("small", "小规模"), ("medium", "中规模"), ("large", "大规模"))):
        b.text(416+j*768, 229, title, 29, INK, True, "mm")
        for i, family in enumerate(FAMILY):
            row = selected.get((family, coarse))
            x, y = 39+j*768, 273+i*455
            b.box((x, y, x+746, y+435), WHITE, 18)
            b.text(x+26, y+42, f"{family}    {FAMILY[family]}", 26, INK, True)
            if row is None:
                b.text(x+373, y+216, "暂无候选图", 28, MUTED, anchor="mm")
                continue
            b.text(x+716, y+42, f"{row['candidate']}    /    {row['scale']}", 23, SEA, True, "rm")
            path = _under(run, row["png"])
            raw = path.read_bytes()
            if sha256(raw).hexdigest().upper() != row["png_sha256"]:
                raise ValueError("atlas_source_image_changed")
            if not row["accepted"]:
                b.text(x+373, y+220, "拒收    /    查阅候选图", 26, ALERT, True, "mm")
            else:
                with Image.open(BytesIO(raw)) as im:
                    crop = im.crop(AXON)
                    crop = crop.resize(_point(703, 268), Image.Resampling.LANCZOS)
                    b.image.paste(crop, _point(x+21, y+87))
            b.line((x+24, y+362), (x+722, y+362))
            b.text(x+26, y+397, f"{row['m']} × {row['n']} 格     /     {row.get('members', '–')} 杆", 22, MUTED)
            b.text(x+716, y+397, "最小夹角   " + _number(row.get("min_angle_deg"), 4, "°"), 22, INK, anchor="rm")
    b.text(45, 1684, "每格对应一个指定抽核席，各图独立缩放。所有候选及失败记录见 index.html。", 24, MUTED)
    b.text(2313, 1684, "上弦 Φ159×6    /    下弦 Φ159×6    /    腹杆 Φ114×4 mm", 23, INK, anchor="rm")
    b.save(run, "atlas/overview.png")


def _navigation(run, rows):
    links = []
    for row in rows:
        png = escape(Path(row["png"]).name)
        role, family, category = row["role"], row["family"], row["category"]
        selected = "★ " if row["star"] else ""
        flag = "接收" if row["accepted"] else "拒收"
        retry = "" if row["candidate"].endswith("_k01") else "补样"
        status = escape(str(row.get("primary_reason") or "")) if not row["accepted"] else ""
        badge = "ok" if row["accepted"] else "reject"
        files = (("geometry.json", "几何原件"), ("cells.csv", "逐格表"),
                 ("kinematics.json", "刚度与谱"), ("result.json", "候选记录"))
        source = "geometries/" + row["candidate"] + "/"
        evidence = "".join(f'<a href="../{source}{filename}">{label}</a>'
                           for filename, label in files if (run / source / filename).is_file())
        links.append(f"""<article data-tags="{family} {row['scale']} {selected}{flag} {retry} {role}">
<a href="{png}" target="_blank"><strong>{selected}{escape(row['candidate'])}</strong>
<span class="{badge}">{flag} {retry}</span>
<h2>{family} {FAMILY[family]} · {row['scale']} · {CATEGORY[category]}</h2>
<img loading="lazy" alt="{family} {row['candidate']} 四联图" width="2400" height="1720" src="{png}">
<div>{role} {USE[role]}　·　{row['m']} × {row['n']} 格　·　{row.get('members','–')} 杆</div>
<p>最小夹角 {_number(row.get('min_angle_deg'),5,'°')}　·　法向锥深 {_number(row.get('min_normal_depth_m'),6,' m')}</p>
<small>{status or ('局部抽点 ' + escape(str(row.get('selected_node_id','–'))))}</small></a>
<nav>{evidence}</nav></article>""")
    options = "".join(f'<option value="{code}">{caption}</option>' for code, caption in (
        ("", "全部记录"), ("★", "九格抽核"), ("拒收", "拒收"), ("补样", "补样"), ("F1", "F1 平板"),
        ("C1", "C1 柱面"), ("C2", "C2 球面"), *((s, s) for s in ("S1", "S2", "S3", "S4", "S5"))))
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>P2.1-B · 开发样板复核图册</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff4f6;color:#14334a;font:16px/1.55 "Microsoft YaHei",sans-serif}
main,header>div{max-width:1650px;margin:auto;padding:26px 3vw}header{background:#102b42;color:white;border-left:9px solid #f3ba4e}
header a{color:#f3ba4e;margin-right:24px}header p{color:#c5dee7}h1{margin:9px 0}h2{font-size:18px}
section{display:grid;gap:18px;grid-template-columns:repeat(auto-fit,minmax(min(100%,355px),1fr))}
article{background:white;border-radius:12px;border:1px solid #d6e1e6}article:hover{border-color:#007566}
article>a{display:block;padding:21px 21px 13px;text-decoration:none;color:inherit}img{width:100%;height:auto;margin-bottom:11px}
nav{display:flex;flex-wrap:wrap;gap:14px;margin:0 21px 19px;border-top:1px solid #d6e1e6;padding-top:13px}
nav a{color:#006b5d;font-size:14px;text-underline-offset:4px}
span{float:right}.ok{color:#007566}.reject{color:#b44421}small,p{color:#4a6475;font-size:14px}
select{padding:8px 18px;border:1px solid #b5c7ce;background:white;border-radius:5px;font:inherit;margin:0 20px 25px 8px}
</style>"""
    page += f"""<header><div>{VERSION}　 / 　P2.1-B　 / 　{escape(run.name)}<h1>开发样板复核图册</h1>
<p>每次尝试按登记顺序展示。★ 为九格指定抽核席，拒收、补样和异常另核。技术接收不代表已完成人工核图。</p>
<a href="overview.png">九格总览</a><a href="../rejection_ledger.csv">候选台账</a>
<a href="../geometry_checks.csv">几何与机构</a><a href="../split_audit.csv">分组审计</a></div></header>
<main><label>筛选 <select id="filter">{options}</select></label><output id="count">{len(rows)} 次尝试</output>
<section>{''.join(links)}</section></main>"""
    page += """<script>
const select=document.getElementById('filter')
select.onchange=()=>{let n=0
 for(const item of document.querySelectorAll('article')) {
  item.hidden=!!select.value&&!item.dataset.tags.split(' ').includes(select.value)
  if(!item.hidden) n++
 }
 document.getElementById('count').textContent=n+' 次尝试'
}
</script></html>"""
    _write(run, "atlas/index.html", page.encode("utf-8"))


def finish(run, rows):
    run = Path(run).resolve(strict=True)
    _overview(run, rows)
    _navigation(run, rows)
    return ["atlas/overview.png", "atlas/index.html"]
