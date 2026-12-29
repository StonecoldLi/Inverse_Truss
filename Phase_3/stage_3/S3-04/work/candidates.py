"""S3-04 · SI nominal columns and the design-only S3-05 handoff.

Pure transforms of the supplied open arrays. No access to historical scores,
sample keys, old load channels or evaluation outputs. Only loads() builds AX.
"""
import hashlib
import json
import math
import numpy as np


ROLES = ('upper_chord', 'lower_chord', 'web')
DESIGN = ('C06', 'WX', 'WY', 'AY', 'skew30', 'skew45', 'skew60')


def _scale(a, target):
    norm = float(np.linalg.norm(a))
    if not (norm > 1e-12 and target > 1e-12 and np.isfinite([norm, target]).all()):
        raise ValueError('No valid nonzero free force for normalization')
    return a * (target / norm)


def loads(x):
    """Return free-by-5 force in N: C06, WX, WY, AY, AX (last for audit only)."""
    xyz, conn, free = x['xyz_m'], x['connectivity'], x['free']
    fit = x['force'].reshape(2, xyz.size).T[free].astype(np.float64, copy=False)
    target = float(np.linalg.norm(fit[:, 1]))
    top = np.unique(conn[x['member_role'] == 'upper_chord'])
    mid = 0.5 * (xyz.min(axis=0) + xyz.max(axis=0))

    def on(nodes, axis, sign):
        vec = np.zeros(xyz.size)
        vec[3 * nodes + axis] = sign
        return _scale(vec[free], target)

    wy = on(top, 1, 1.0)
    ay = on(top[xyz[top, 1] >= mid[1]], 2, -1.0)
    ax = on(top[xyz[top, 0] >= mid[0]], 2, -1.0)
    return np.column_stack((fit, wy, ay, ax))


def _design_forces(first_four):
    wx, wy = first_four[:, 1], first_four[:, 2]
    target = float(np.linalg.norm(wx))
    mix = []
    for deg in (30, 45, 60):
        r = math.radians(deg)
        v = math.cos(r) * (wx / target) + math.sin(r) * (wy / float(np.linalg.norm(wy)))
        mix.append(_scale(v, target))
    return np.column_stack([first_four] + mix)


def export(g, x, F, z, U, out):
    """Write one open design NPZ. U is ||delta C||_F [m/N] at d=0.10."""
    g = int(g)
    if g not in range(25, 35):
        raise ValueError('The design library is restricted to G25-G34')
    xyz, free, conn = x['xyz_m'], x['free'], x['connectivity']
    role = np.asarray(x['member_role'], dtype=str)
    z = np.asarray(z, dtype=np.int64).reshape(-1)
    U = np.asarray(U, dtype=np.float64).reshape(-1)
    n, m, nz = len(xyz), len(conn), len(z)
    if len(U) != m or not np.isfinite(U).all() or np.any(U < 0) or set(role) != set(ROLES):
        raise ValueError('Invalid nominal weights or missing class')
    if not np.array_equal(np.sort(z), np.flatnonzero(free % 3 == 2)) or nz == 0:
        raise ValueError('Station order must list each free Z once')
    row = np.full(xyz.size, -1, dtype=np.int64)
    row[free] = np.arange(len(free))
    row = row.reshape(n, 3)
    nodes = free[z] // 3
    triplets = row[nodes]
    if np.any(triplets < 0) or not np.array_equal(triplets[:, 2], z):
        raise ValueError('Station lacks a complete XYZ triple')
    force = _design_forces(F[:, :4])
    norms = np.linalg.norm(force, axis=0)
    if (force.shape != (len(free), len(DESIGN)) or not np.isfinite(norms).all()
            or np.min(norms) <= 0 or not np.allclose(norms[1:], norms[1], atol=0, rtol=1e-12)):
        raise ValueError('Invalid nominal load matrix or force norm')
    primary = np.empty(m)
    mech = np.empty(m)
    counts, fallback = {}, []
    for name in ROLES:
        mask = role == name
        counts[name] = count = int(mask.sum())
        primary[mask] = 1.0 / (30 * count)
        total = float(U[mask].sum())
        if total == 0:
            fallback.append(name)
            mech[mask] = primary[mask]
        else:
            mech[mask] = U[mask] / total / 30
        if not np.allclose([primary[mask].sum(), mech[mask].sum()], 1 / 30, atol=1e-14, rtol=0):
            raise ArithmeticError('Invalid weight sum')

    lower = np.flatnonzero(role == 'lower_chord')
    ends = conn[lower]
    delta = xyz[ends[:, 1]] - xyz[ends[:, 0]]
    L = np.linalg.norm(delta, axis=1)
    if np.any(L <= 0) or not np.allclose(L, np.asarray(x['length_m']).reshape(-1)[lower],
                                        atol=1e-9, rtol=1e-7):
        raise ValueError('Invalid lower chord geometry')
    # Axial extension divided by length. Constrained components contribute zero.
    b = np.column_stack((-delta, delta)) / L[:, None] ** 2
    loc = row[ends].reshape(len(ends), 6)
    b[loc < 0] = 0

    folder = out / 'design'
    folder.mkdir(exist_ok=True)
    path = folder / f'G{g}.npz'
    with path.open('xb') as f:
        np.savez(f, g=g, F_N=force, load_id=np.array(DESIGN), free0=free, free1=free+1,
                 xyz_m=xyz, row_by_node0=row, z_order0=z, xyz_rows0=triplets,
                 station_node0=nodes, station_node1=nodes+1, station_rank1=np.arange(1, nz+1),
                 member0=np.arange(m), member1=np.arange(1, m+1), member_role=role,
                 conn0=conn, conn1=conn+1, lower0=lower, lower1=lower+1,
                 strain_rows0=loc, strain_coef_per_m=b,
                 U_m_per_N=U, w_primary=primary, w_mech=mech)
    p = (35*nz+99)//100
    budget = 12*p
    prefixes = []
    for pct in [1, 10, 35, 55, 100]:
        h = (pct*nz+99)//100
        prefixes.append(dict(pct=pct, stations=h, scalars_Z_2L=4*h, scalars_XYZ_2L=12*h,
                             XYZ_2L_over_budget=12*h > budget))
    return dict(g=g, file=path.relative_to(out).as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), n_nodes=n, n_free=len(free),
                nZ=nz, n_members=m, role_counts=counts, mechanical_fallback=fallback,
                free_force_L2_N=dict(zip(DESIGN, norms.tolist())),
                p_XYZ35=p, max_scalars=budget, max_stations_XYZ_3L=budget//18,
                unused_scalars_XYZ_3L=budget%18, same_sites_XYZ_3L=18*p, prefixes=prefixes)


def finish(rows, out):
    """Finalize the design index. Missing graphs never receive imputed weights."""
    rows = sorted(rows, key=lambda r: r['g'])
    present = {r['g'] for r in rows}
    expected = set(range(25, 35))
    if len(rows) != len(present) or not present.issubset(expected):
        raise ValueError('Duplicate or out-of-scope graph in the design library')
    meta = {
        'version': 'S3-04 v1.0 / 2026-12-26',
        'scope': '只读柱面名义设计候选。未验证现场加载、传感安装与可达性，未做 05 选点或确认。',
        'complete': present == expected, 'missing': sorted(expected - present),
        'read': '仅向设计侧提供本索引和 design/。相对本文件核 SHA256 后 np.load(..., allow_pickle=False)。',
        'design_load_ids': list(DESIGN),
        'nominal_baseline': ['C06', 'WX'],
        'simulation_only': list(DESIGN[2:]),
        'forces': {
            'F_N': '列序见 load_id，行为 free0 的原序。C06 与 WX 取登记名义 C06 和 W+X 的自由行原值。',
            'WY': '上弦节点等 +Y 力。上弦节点取所有 upper_chord 两端的并集。',
            'AY': '上弦中 y ≥ 全图 y 极值中点的节点等 −Z 力。',
            'skew': 'cos θ × 单位 WX + sin θ × 单位 WY，θ 取 30、45、60 度。系数角不保证等于空间夹角。',
            'amplitude': '模拟力在剔除约束后缩放至 WX 自由力二范数。固定 C06、替换 WX 为同范数列。线性组合不产生额外独立观测。',
            'evaluation_only': 'AX 专供评价端设计外诊断，未打包。原五载已见，不能称盲测。严禁按 AX、五载评分或历史成绩选择设计、定权或调参。'
        },
        'indices': {
            'convention': '下标 0/1 表示零基/一基。node0 的 X、Y、Z 全局自由度号依次为 3×node0 + (0,1,2)。',
            'free0': '约化行到全局自由度的映射。row_by_node0 按节点、XYZ 给出约化行，−1 表示约束。xyz_m 按节点给出坐标。',
            'z_order0': '开放原增益 100_z 序的自由行。station_node0/1 对应节点，station_rank1 从一开始，xyz_rows0 每行同站 XYZ。仅水平自由的支座只计入全自由对照。',
            'member0': '与 member1、member_role、conn0/1、U_m_per_N、w_primary、w_mech 逐行对应。conn0/1 保留原端序。',
            'lower0': '下弦应变候选杆，另有 lower1。strain_rows0 按两端 XYZ 排列，−1 项取零，严禁作负索引。strain_coef_per_m 乘相应位移 m 后逐行求和得无量纲轴向应变，拉伸为正。'
        },
        'weights': {
            'w_primary': '图等权，图内三类等权，类内均匀。每杆 1/(30×图内该类杆数)。',
            'w_mech': '同一图类质量 1/30，按 10% 折减无权柔度 U 在图类内占比分配，总和为零回退均匀。仅副指标。',
            'mass': '每图每类 1/30，十图合一。若缺图保留缺额。仅设计与汇总使用，不为推断端提供真值。'
        },
        'budget': {
            'primary': '两载，每载独立健康及当前各一帧，同站同向。XYZ 每站 12 标量，上限 12⌈0.35 nZ⌉。Z 每站 4。重复逐项计数，另报加载及重新架设。',
            'precision': '每方向每帧 1.25 μm，独立差分标准差 √2 × 1.25 μm。共用帧或漂移需传播协方差。应变未给标定噪声，不能沿用位移精度。',
            'extensions': '两载一个应变通道占 4 标量，等额替换一个位移分量。三载同预算 XYZ 取上限整除 18，同站数超额 50%。前缀按比例上取整，超额只作资源描述。'
        },
        'graphs': rows
    }
    with (out / 'library.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(meta, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')
