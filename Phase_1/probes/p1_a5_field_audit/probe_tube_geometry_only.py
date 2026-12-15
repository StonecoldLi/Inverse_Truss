"""Run P1-A5: LAS section geometry and independent streaming TXT summaries."""

from collections import Counter
import hashlib
import json
import os
import struct
import sys
from time import perf_counter
import warnings

import numpy as np

from build_field_metadata_checklist import DATA, HERE, checklist, inventory, snapshot


LAS = '珠海项目/圆柱结构点云.las'
TZ = '通州项目/20241218扫描数据（单体7荷载试验期间）'
SCANS = {
    '20241122': f'{TZ}/20241122-8mm-RGB/20241122-8mm-RGB.txt',
    '20241123': f'{TZ}/20241123-RGB/20241123-RGB.txt',
}
SEED = 20261130
SECTION_COUNT = 25
HELD_OUT = tuple(range(2, SECTION_COUNT, 5))
SECTORS = 72
CELL_WIDTH = np.array([2.0, 2.0, 0.5])
BLOCK_BYTES = 4 * 1024**2


def quartiles(values):
    return dict(zip(('q25', 'q50', 'q75'), np.quantile(values, [0.25, 0.5, 0.75]).tolist()))


def read_las(path):
    raw = path.read_bytes()
    if len(raw) < 227 or raw[:4] != b'LASF' or raw[24:26] != bytes((1, 2)):
        raise ValueError('Expected LAS 1.2')
    header_size, offset, vlr_count, fmt, stride, count = struct.unpack_from('<HIIBHI', raw, 94)
    if fmt != 0 or stride < 20 or not count or offset + stride * count != len(raw):
        raise ValueError('Unexpected LAS format 0 record size or count')
    scale = np.array(struct.unpack_from('<3d', raw, 131))
    translate = np.array(struct.unpack_from('<3d', raw, 155))
    xyz = np.ndarray((count, 3), dtype='<i4', buffer=raw, offset=offset,
                     strides=(stride, 4)) * scale + translate
    if not np.isfinite(xyz).all() or not np.all(scale > 0):
        raise ValueError('Non-finite coordinates or invalid scale')

    vlrs = []
    cursor = header_size
    for _ in range(vlr_count):
        if cursor + 54 > offset:
            raise ValueError('Truncated LAS VLR header')
        user, record, size = struct.unpack_from('<16sHH', raw, cursor + 2)
        cursor += 54
        if cursor + size > offset:
            raise ValueError('Truncated LAS VLR payload')
        payload = raw[cursor:cursor + size]
        user = user.rstrip(b'\0').decode('ascii')
        vlr = {'user_id': user, 'record_id': record, 'payload_bytes': size}
        if (user, record) == ('LASF_Projection', 34735):
            directory = np.frombuffer(payload, dtype='<u2')
            revision, entries = directory[:3], int(directory[3])
            vlr['geokey_directory_version'] = revision.tolist()
            vlr['geokey_entries'] = [dict(zip(('key_id', 'location', 'count', 'value'), row.tolist()))
                                     for row in directory[4:4 + 4 * entries].reshape(entries, 4)]
        vlrs.append(vlr)
        cursor += size
    return xyz, {
        'byte_count': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(), 'version': [1, 2],
        'point_format': fmt, 'point_records': count, 'point_offset_bytes': offset,
        'gen_software': raw[58:90].rstrip(b'\0 ').decode('ascii', errors='replace'),
        'scale': scale.tolist(), 'offset': translate.tolist(), 'vlrs': vlrs,
        'header_bbox_max_min_order': list(struct.unpack_from('<6d', raw, 179)),
    }


def fit_circle(points, rng):
    """Select an annulus by consensus, then refine its radial least squares."""
    anchor = np.median(points, axis=0)
    points = points - anchor
    q10, q90 = np.quantile(points, [0.1, 0.9], axis=0)
    width = np.linalg.norm(q90 - q10)
    if len(points) < 100 or width <= 0:
        raise ValueError('Sparse or degenerate section')
    band = 0.04 * width
    sample = points[rng.choice(len(points), min(1024, len(points)), replace=False)]
    best_count = 0
    best = None
    for indices in rng.integers(0, len(sample), size=(768, 3)):
        a, b, c = sample[indices]
        first, second = b - a, c - a
        coeff = 2 * np.stack([first, second])
        if abs(np.linalg.det(coeff)) < 1e-4 * width**2:
            continue
        center = np.linalg.solve(coeff, [b @ b - a @ a, c @ c - a @ a])
        radius = np.linalg.norm(a - center)
        if not 0.15 * width < radius < 2 * width:
            continue
        support = np.count_nonzero(np.abs(np.linalg.norm(sample - center, axis=1) - radius) <= band)
        if support > best_count:
            best_count = support
            best = np.r_[center, radius]
    if best is None or best_count < 0.25 * len(sample):
        raise ValueError('No circle consensus for training section')

    for _ in range(12):
        delta = best[:2] - points
        distance = np.linalg.norm(delta, axis=1)
        residual = distance - best[2]
        keep = (np.abs(residual) <= band) & (distance > 0)
        jacobian = np.column_stack((delta[keep] / distance[keep, None], -np.ones(keep.sum())))
        step = np.linalg.lstsq(jacobian, residual[keep], rcond=None)[0]
        best -= step
        if np.linalg.norm(step) <= 1e-8 * width:
            break
    return np.r_[best[:2] + anchor, best[2], band]


def circle_metrics(points, model):
    center, radius, band = model[:2], model[2], model[3]
    relative = points - center
    abs_residual = np.abs(np.linalg.norm(relative, axis=1) - radius)
    near = abs_residual <= band
    angle = np.arctan2(relative[near, 1], relative[near, 0]) % (2 * np.pi)
    angle_bin = np.minimum((angle * SECTORS / (2 * np.pi)).astype(int), SECTORS - 1)
    counts = np.bincount(angle_bin, minlength=SECTORS)
    observed = counts >= 5
    occupied_index = np.flatnonzero(observed)
    if len(occupied_index):
        gap = int(np.diff(np.r_[occupied_index, occupied_index[0] + SECTORS]).max()) - 1
    else:
        gap = SECTORS
    return abs_residual, {
        'point_count': len(points), 'radial_shell_count': int(near.sum()),
        'radial_shell_fraction': float(near.mean()), 'angle_sector_counts': counts.tolist(),
        'unobserved_arc_fraction': float((~observed).mean()),
        'largest_unobserved_arc_degrees': gap * 360 / SECTORS,
        'center_xy_raw': center.tolist(), 'radius_raw': float(radius), 'shell_half_width_raw': float(band),
        'absolute_radial_residual_raw': quartiles(abs_residual),
        'shell_absolute_radial_residual_raw': quartiles(abs_residual[near]) if near.any() else None,
    }


def tube_geometry(path):
    start = perf_counter()
    xyz, header = read_las(path)
    read_seconds = perf_counter() - start
    bounds = np.array([xyz.min(axis=0), xyz.max(axis=0)])
    span = bounds[1] - bounds[0]
    # Exclude the isolated far-away XY streak from tube fits only. Retain all raw LAS metrics.
    xy_reference = np.median(xyz[:, :2], axis=0)
    candidate = xyz[np.linalg.norm(xyz[:, :2] - xy_reference, axis=1) <= 5]
    candidate_bounds = np.array([candidate.min(axis=0), candidate.max(axis=0)])
    candidate_span = candidate_bounds[1] - candidate_bounds[0]
    edges = np.linspace(*candidate_bounds[:, 2], SECTION_COUNT + 1)
    mid = (edges[1:] + edges[:-1]) / 2
    section = np.clip(np.searchsorted(edges, candidate[:, 2], side='right') - 1, 0, SECTION_COUNT - 1)
    train = [i for i in range(SECTION_COUNT) if i not in HELD_OUT]
    xy = [candidate[section == i, :2] for i in range(SECTION_COUNT)]
    rng = np.random.default_rng(SEED)
    models, failures = {}, {}
    for i in train:
        try:
            models[i] = fit_circle(xy[i], rng)
        except ValueError as error:
            failures[i] = str(error)
    fit_ids = np.array(sorted(models))
    if fit_ids[0] >= min(HELD_OUT) or fit_ids[-1] <= max(HELD_OUT):
        raise ValueError('A holdout has no training fit on both sides')
    predicted = np.column_stack([np.interp(mid, mid[fit_ids], column)
                                 for column in np.array(list(models.values())).T])
    rows, validation = [], []
    for i in range(SECTION_COUNT):
        residual, row = circle_metrics(xy[i], predicted[i])
        if i in HELD_OUT:
            validation.append(residual)
        model_status = 'fitted' if i in models else 'interpolated'
        sources = [i + 1] if i in models else [int(fit_ids[fit_ids < i][-1] + 1),
                                               int(fit_ids[fit_ids > i][0] + 1)]
        row.update(section_id=i + 1, holdout=i in HELD_OUT,
                   z_interval_raw=edges[i:i + 2].tolist(), z_center_raw=float(mid[i]),
                   model_status=model_status, model_source_section_ids=sources,
                   local_fit_failure=failures.get(i))
        rows.append(row)

    train_rows = [rows[i] for i in models]
    gaps = [row['largest_unobserved_arc_degrees'] for row in train_rows]
    shell_share = [row['radial_shell_fraction'] for row in train_rows]
    # Diagnostic only: a >=180° blind arc makes center recovery extrapolate across a half circle.
    coverage_ok = not failures and max(gaps) < 180 and min(shell_share) >= 0.7
    blind = [row['unobserved_arc_fraction'] for row in train_rows]
    unit_keys = {key['key_id']: key['value'] for vlr in header['vlrs']
                 for key in vlr.get('geokey_entries', []) if key['key_id'] in (3076, 4099)
                 and key['location'] == 0 and key['count'] == 1}
    declared_metres = unit_keys == {3076: 9001, 4099: 9001}
    return {
        'path': LAS, 'header': header,
        'coordinate_unit_status': 'LAS 平面与垂直单位均声明为米，实地尺度待台账对账' if declared_metres else '单位待核',
        'geokey_declares_metres': declared_metres,
        'geokey_raw_unit_values': unit_keys,
        'bbox_xyz_min_raw': bounds[0].tolist(), 'bbox_xyz_max_raw': bounds[1].tolist(),
        'xyz_span_raw': span.tolist(), 'point_count': len(xyz),
        'density_points_per_bbox_cubic_raw_unit': float(len(xyz) / np.prod(span)),
        'density_points_per_raw_z_unit': float(len(xyz) / span[2]),
        'section_candidate_xy_reference_raw': xy_reference.tolist(),
        'section_candidate_xy_clip_radius_raw': 5,
        'section_candidate_count': len(candidate), 'section_excluded_count': len(xyz) - len(candidate),
        'section_candidate_bbox_raw': candidate_bounds.tolist(),
        'section_candidate_density_points_per_bbox_cubic_raw_unit': float(len(candidate) / np.prod(candidate_span)),
        'sections': rows, 'train_section_ids': [i + 1 for i in train],
        'training_sections_without_local_circle': [i + 1 for i in failures],
        'holdout_section_ids': [i + 1 for i in HELD_OUT], 'holdout_fraction': len(HELD_OUT) / SECTION_COUNT,
        'holdout_point_count': sum(len(x) for x in validation),
        'holdout_absolute_radial_residual_raw_pointwise': quartiles(np.concatenate(validation)),
        'holdout_section_median_residual_raw': quartiles([rows[i]['absolute_radial_residual_raw']['q50']
                                                        for i in HELD_OUT]),
        'angular_sector_degrees': 360 / SECTORS, 'minimum_points_per_observed_sector': 5,
        'train_unobserved_arc_fraction': quartiles(blind),
        'train_unobserved_arc_fraction_range': [min(blind), max(blind)],
        'holdout_unobserved_arc_fraction': quartiles([rows[i]['unobserved_arc_fraction'] for i in HELD_OUT]),
        'train_largest_unobserved_arc_degrees': max(gaps),
        'train_radial_shell_fraction_range': [min(shell_share), max(shell_share)],
        'coverage_diagnostic_pass': coverage_ok,
        'centerline_status': '截面候选中心已提取，实物中心线待核' if coverage_ok else '截面覆盖或纯度不足，中心线待核',
        'current_in_place_sagitta': None,
        'sagitta_status': '需复核实地尺度和端部' if coverage_ok else '遮挡或混杂导致当前在位矢高不可可靠估计',
        'seconds': {'read_and_decode': read_seconds, 'section_geometry': perf_counter() - start - read_seconds},
    }


def parse_xyz(block):
    """Fast path validates the six comma-separated fields on each line."""
    if not block.endswith(b'\n'):
        block += b'\n'
    raw = np.frombuffer(block, dtype=np.uint8)
    delimiters = raw[(raw == 44) | (raw == 10)]
    line_count = block.count(b'\n')
    if len(delimiters) == 6 * line_count and (delimiters[5::6] == 10).all():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            values = np.fromstring(block.replace(b',', b' '), dtype=float, sep=' ')
        if len(values) == 6 * line_count and np.isfinite(values).all():
            return values.reshape(-1, 6)[:, :3], line_count, 0, 0
    valid, invalid, nonfinite = [], 0, 0
    for line in block.splitlines():
        fields = line.split(b',')
        if len(fields) != 6:
            invalid += 1
            continue
        try:
            row = [float(value) for value in fields]
        except ValueError:
            invalid += 1
            continue
        if not np.isfinite(row).all():
            nonfinite += 1
            continue
        valid.append(row[:3])
    return np.array(valid, dtype=float).reshape(-1, 3), line_count, invalid, nonfinite


def add_voxels(counts, xyz):
    voxel = np.floor(xyz / CELL_WIDTH).astype(np.int64)
    # Pack signed 21-bit indices for fast 1D unique counts per streamed block.
    limit = 1 << 20
    if np.any(np.abs(voxel) >= limit):
        raise ValueError('Raw coordinates exceed voxel index range')
    voxel += limit
    packed = (voxel[:, 0] << 42) | (voxel[:, 1] << 21) | voxel[:, 2]
    keys, frequency = np.unique(packed, return_counts=True)
    counts.update(dict(zip(keys.tolist(), frequency.tolist())))


def spatial_summary(counts):
    limit = 1 << 20
    mask = (1 << 21) - 1
    columns = {}
    z_counts = Counter()
    for key, count in counts.items():
        i, j, k = (key >> 42) - limit, ((key >> 21) & mask) - limit, (key & mask) - limit
        columns.setdefault((i, j), {})[k] = count
        z_counts[k] += count

    lower = {}
    lower_totals = Counter()
    for xy, vertical in columns.items():
        # Tiny bins do not establish a surface. Keep the first bin with at least 100 points.
        bins = [k for k, n in vertical.items() if n >= 100]
        if bins:
            floor = min(bins)
            lower[xy] = floor
            lower_totals[floor] += 1

    # Screen for a laterally recurring lowest occupied layer in each native frame.
    candidates = []
    for k, _ in lower_totals.most_common(3):
        if k >= np.median(list(z_counts)):
            continue
        tiles = {xy for xy, floor in lower.items() if floor == k}
        adjacent = {xy for xy in tiles if any((xy[0] + dx, xy[1] + dy) in tiles
                                             for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))}
        candidates.append({'z_lower_raw': float(k * CELL_WIDTH[2]), 'tile_count': len(tiles),
                           'tiles_with_adjacent_candidate': len(adjacent),
                           'point_count': sum(columns[xy][k] for xy in tiles),
                           'example_xy_indices': [list(xy) for xy in sorted(adjacent)[:8]]})

    vertical_clues = []
    levels = {int(round(row['z_lower_raw'] / CELL_WIDTH[2])) for row in candidates
              if row['tiles_with_adjacent_candidate'] > 1}
    for xy, floor in lower.items():
        if floor not in levels:
            continue
        column = columns[xy]
        run = 0
        while column.get(floor + run, 0) >= 25:
            run += 1
        if run >= 7:
            vertical_clues.append({'xy_indices': list(xy), 'z_lower_raw': float(floor * CELL_WIDTH[2]),
                                   'consecutive_z_bins': run})
    vertical_clues.sort(key=lambda row: (-row['consecutive_z_bins'], row['xy_indices']))
    return {
        'occupied_xy_tiles': len(columns), 'occupied_xyz_voxels': len(counts),
        'xy_density_points_per_raw_unit_squared': quartiles([sum(z.values()) / np.prod(CELL_WIDTH[:2])
                                                            for z in columns.values()]),
        'xyz_density_points_per_raw_unit_cubed': quartiles([n / np.prod(CELL_WIDTH) for n in counts.values()]),
        'z_bin_counts': [[float(k * CELL_WIDTH[2]), n] for k, n in sorted(z_counts.items())],
        'low_layer_candidates': candidates,
        'vertical_column_candidate_count': len(vertical_clues), 'vertical_column_examples': vertical_clues[:8],
        'stable_region_status': '待按地面、支墩或稳定标靶台账核对',
    }


def scan_tongzhou(path, path_id):
    start = perf_counter()
    counts = Counter()
    digest = hashlib.sha256()
    file_bytes = lines = invalid = nonfinite = points = 0
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    with path.open('rb') as stream:
        while block := stream.read(BLOCK_BYTES):
            if not block.endswith(b'\n'):
                rest = stream.readline(4096)
                if len(rest) == 4096 and not rest.endswith(b'\n'):
                    raise ValueError('TXT record exceeds boundary-read limit')
                block += rest
            file_bytes += len(block)
            digest.update(block)
            xyz, line_count, bad_count, nonfinite_count = parse_xyz(block)
            lines += line_count
            invalid += bad_count
            nonfinite += nonfinite_count
            if len(xyz):
                points += len(xyz)
                lower = np.minimum(lower, xyz.min(axis=0))
                upper = np.maximum(upper, xyz.max(axis=0))
                add_voxels(counts, xyz)
    if not points or sum(counts.values()) != points or points + invalid + nonfinite != lines:
        raise ValueError('TXT record accounting mismatch')
    return {
        'path': path_id, 'byte_count': file_bytes, 'sha256': digest.hexdigest(),
        'point_count': points, 'line_count': lines, 'invalid_lines': invalid,
        'nonfinite_lines': nonfinite, 'xyz_min_raw': lower.tolist(), 'xyz_max_raw': upper.tolist(),
        'xyz_span_raw': (upper - lower).tolist(), 'grid_cell_width_xyz_raw': CELL_WIDTH.tolist(),
        'grid_origin_xyz_raw': [0, 0, 0], 'coordinate_unit_status': '单位和两期原生坐标基准待核',
        **spatial_summary(counts), 'seconds': perf_counter() - start,
    }


def verify(assets, tube, periods, before):
    ar = assets['metric_zip']
    transforms = [m['transform'] for archive in ar.values() for m in archive['members'] if 'transform' in m]
    duplicate_scopes = sorted(group['scope'] for group in assets['duplicate_groups'])
    same_day = next(g for g in assets['duplicate_groups'] if g['scope'] == 'within_project')
    held = [s for s in tube['sections'] if s['holdout']]
    fitted_ids = {s['section_id'] for s in tube['sections'] if s['model_status'] == 'fitted'}
    check = {
        'asset_counts_and_phase0_reconciliation': assets['asset_count'] == 57 and
        not assets['phase0_paths_missing_or_size_changed'] and not assets['phase0_paths_missing_now'],
        'two_exact_duplicates_and_cross_project_quarantine': assets['content_unique_count'] == 55 and
        duplicate_scopes == ['cross_project', 'within_project'] and
        all(g['canonical_for_probe'] is None for g in assets['duplicate_groups'] if g['scope'] == 'cross_project'),
        'wrp_rar_and_zip_listing': len(assets['wrp']) == 10 and len(assets['rar']) == 5 and len(ar) == 2 and
        all(a['phase0_first_members_confirmed'] for a in assets['rar'].values()),
        'zip_matrix_count_and_integrity': sorted(a['matrix_count'] for a in ar.values()) == [6, 8] and
        all(t['homogeneous_row_max_error'] <= 1e-12 and t['rotation_orthogonality_frobenius'] <= 1e-7 and
            abs(t['rotation_determinant'] - 1) <= 1e-7 for t in transforms),
        'las_records_bounds_and_sections': tube['point_count'] == 266_533 and
        tube['point_count'] == tube['section_excluded_count'] + sum(s['point_count'] for s in tube['sections']) and
        np.all(np.array(tube['bbox_xyz_max_raw']) > np.array(tube['bbox_xyz_min_raw'])),
        'heldout_sections_use_training_models_only': len(held) == 5 and len(tube['sections']) == 25 and
        tube['holdout_fraction'] == 0.2 and not fitted_ids.intersection(tube['holdout_section_ids']) and
        all(len(s['model_source_section_ids']) == 2 and set(s['model_source_section_ids']) <= fitted_ids and
            s['model_source_section_ids'][0] < s['section_id'] < s['model_source_section_ids'][1] for s in held),
        'two_txt_full_reads_and_duplicate_hash_match': set(periods) == set(SCANS) and
        same_day['canonical_for_probe'] == SCANS['20241122'] and same_day['sha256'] == periods['20241122']['sha256'] and
        all(s['byte_count'] == before[s['path']][0] and s['point_count'] > 0 and
            sum(count for _, count in s['z_bin_counts']) == s['point_count'] for s in periods.values()),
        'asset_path_size_and_mtime_unchanged': snapshot() == before,
    }
    return {name: bool(value) for name, value in check.items()}


def report(result):
    assets, las, periods = result['inventory'], result['zhuhai_las'], result['tongzhou_streams']
    residual = las['holdout_absolute_radial_residual_raw_pointwise']
    section_residual = las['holdout_section_median_residual_raw']
    arcs = las['train_unobserved_arc_fraction']
    arc_range = las['train_unobserved_arc_fraction_range']
    q = lambda d: ' / '.join(f'{x:,.6g}' for x in d.values())
    vector = lambda xs: '(' + ', '.join(f'{x:.5f}' for x in xs) + ')'
    lines = [
        '# P1-A5 实测点云归档与几何体检', '',
        '## 验收摘要', '',
        f'[事实] 完成 57 份资产映射及 10 WRP、5 RAR、2 Metric ZIP 的只读检查。57 个路径含 {assets["content_unique_count"]} 份不同字节内容。两组字节级重复均经全文件 SHA-256 确认。B01/B02 分别有 6/8 个 4×4 矩阵。详见 [补录核查单](field_metadata_checklist.md) 与 [指标](metrics.json)。', '',
        '[事实] 通州单体 7 无加载分级日志，按 PI 已批准的工单裁决 3 登记为轨 5.2（G/D 级实建几何资产）。两期分别在原坐标系做分箱，整体屋盖配准执行次数为 0。', '',
        '## 珠海单管 LAS', '',
        f'[事实] 全读 `{las["path"]}` 的 {las["point_count"]:,} 点。头部六个包围盒字段均为 0。全点重算 XYZ 最小值 {vector(las["bbox_xyz_min_raw"])}，最大值 {vector(las["bbox_xyz_max_raw"])}，包围盒体密度 {las["density_points_per_bbox_cubic_raw_unit"]:,.2f} 点/m³，沿原始 Z 的投影线密度 {las["density_points_per_raw_z_unit"]:,.2f} 点/m。', '',
        '[事实] LAS 的 `LASF_Projection` VLR 中，平面与垂直单位 GeoKey（3076、4099）都为 9001，文件单位声明为米。量化步长均为 1e−5 m。现场尺度、工程坐标基准和端部仍待导出台账核对。 [ASPRS LAS 1.2](https://www.asprs.org/wp-content/uploads/2010/12/asprs_las_format_v12.pdf) · [OGC GeoTIFF UnitsGeoKey](https://docs.ogc.org/is/19-008r4/19-008r4.html)', '',
        f'[事实] 拟合范围取离全云 XY 中位位置 ≤5 m 的主点簇，远处 {las["section_excluded_count"]:,} 点保留在全云统计。主簇 {las["section_candidate_count"]:,} 点，包围盒体密度 {las["section_candidate_density_points_per_bbox_cubic_raw_unit"]:,.2f} 点/m³。两种体密度均按各自外包围盒估计。', '',
        f'[事实] 主簇沿原生 Z 等宽分为 25 截面。第 {", ".join(map(str, las["holdout_section_ids"]))} 节为 5 个完整留出截面（20%）。训练截面用三点圆共识筛选与径向最小二乘精化，径向壳层半宽取截面 XY 的 Q10–Q90 矩形对角线的 4%。留出圆心、半径和壳层阈值由两侧训练截面插值得到。留出 {las["holdout_point_count"]:,} 点的绝对径向残差 Q25/Q50/Q75 为 {q(residual)} m，5 个逐截面残差中位数的 Q25/Q50/Q75 为 {q(section_residual)} m。指标保留主簇留出截面内的所有点。', '',
        f'[事实] 以 5° 分箱，训练拟合圆的径向壳层内每扇区 ≥5 点视为有覆盖。训练截面未覆盖弧比例中位数 {arcs["q50"]:.2%}、范围 {arc_range[0]:.2%}–{arc_range[1]:.2%}，最长连续未覆盖弧 {las["train_largest_unobserved_arc_degrees"]:.0f}°。该比例反映采样覆盖，遮挡、裁剪与低密度均可能造成空扇区。', '',
        f'[推断] 圆弧覆盖和点簇纯度不足以验证全段单管中心线。径向壳层点比例范围 {las["train_radial_shell_fraction_range"][0]:.2%}–{las["train_radial_shell_fraction_range"][1]:.2%}，第 {", ".join(map(str, las["training_sections_without_local_circle"]))} 个训练截面未得到局部圆的共识。当前在位矢高不可可靠估计，指标为 `null`。各截面的候选圆心和残差已保留供复核。', '',
        '## 通州单体 7 两期分箱', '',
        '[事实] 在各期原生坐标轴上以零点为原点取 2×2×0.5 原始坐标单位体素，沿文件流式累计 XYZ 点数。表中密度四分位数基于非空格子。TXT 坐标单位和基准待核。', '',
        '| 日期 | 有效点／异常行 | XYZ 最小值 → 最大值 | 非空 XY / XYZ 分箱 | XY 密度 Q25/Q50/Q75（点/单位²） | XYZ 密度 Q25/Q50/Q75（点/单位³） |',
        '|---|---:|---|---:|---:|---:|',
    ]
    for date, scan in periods.items():
        lines.append(f'| {date} | {scan["point_count"]:,} / {scan["invalid_lines"] + scan["nonfinite_lines"]:,} | '
                     f'{vector(scan["xyz_min_raw"])} → {vector(scan["xyz_max_raw"])} | '
                     f'{scan["occupied_xy_tiles"]:,} / {scan["occupied_xyz_voxels"]:,} | '
                     f'{q(scan["xy_density_points_per_raw_unit_squared"])} | '
                     f'{q(scan["xyz_density_points_per_raw_unit_cubed"])} |')
    lines.extend(['', '[事实] 每个 XY 格取首个 ≥100 点的 Z 箱。按出现次数筛选低位候选层，以四邻接检查连续性。由低位层起连续 ≥7 个 Z 箱、每箱 ≥25 点的 XY 格，仅记作竖向构件候选。', ''])
    for date, scan in periods.items():
        candidates = ', '.join(f'Z 从 {r["z_lower_raw"]:g} 起的格 {r["tile_count"]} 个（{r["tiles_with_adjacent_candidate"]} 个有相邻格）'
                               for r in scan['low_layer_candidates']) or '未检出'
        lines.append(f'- [事实] {date} 低位候选层为 {candidates}。竖向候选格 {scan["vertical_column_candidate_count"]} 个。')
    lines.extend(['', '[推断] 低位连续格提供非屋盖地面或平台的排查线索，竖向候选格也可能来自墙体或设备。两期稳定区身份与可重复性待台账和独立标靶确认。', '',
                  '## 核验与耗时', '',
                  f'[事实] 执行内置核验 {sum(result["checks"].values())}/{len(result["checks"])} 通过。两期 TXT 流式读取与统计分别用时 '
                  f'{periods["20241122"]["seconds"]:.2f} s、{periods["20241123"]["seconds"]:.2f} s。'
                  f'端到端读取、拟合和核验用时 {result["seconds_before_output"]:.2f} s。源目录 57 个文件的路径、大小、修改时间前后对账一致。', ''])
    return '\n'.join(lines)


def main():
    start = perf_counter()
    before = snapshot()
    print('P1-A5 inventory and archive metadata', flush=True)
    assets = inventory(before)
    print('P1-A5 LAS geometry', flush=True)
    tube = tube_geometry(DATA / LAS)
    periods = {}
    for date, path in SCANS.items():
        print(f'P1-A5 streaming TXT {date}', flush=True)
        periods[date] = scan_tongzhou(DATA / path, path)
        print(f'{date}: {periods[date]["point_count"]:,} points in {periods[date]["seconds"]:.1f} s', flush=True)
    checks = verify(assets, tube, periods, before)
    if not all(checks.values()):
        raise RuntimeError(f'P1-A5 checks failed: {[name for name, ok in checks.items() if not ok]}')
    result = {
        'task': 'P1-A5',
        'environment': {'executable': sys.executable, 'python': sys.version, 'numpy': np.__version__,
                        'PYTHONUTF8': os.environ.get('PYTHONUTF8'), 'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
                        'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS')},
        'seed': SEED, 'input_case_ids': [LAS, *SCANS.values()],
        'inventory': assets, 'zhuhai_las': tube, 'tongzhou_streams': periods, 'overall_roof_registration_count': 0,
        'checks': checks, 'seconds_before_output': perf_counter() - start,
    }
    (HERE / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (HERE / 'field_metadata_checklist.md').write_text(checklist(assets), encoding='utf-8')
    (HERE / 'report.md').write_text(report(result), encoding='utf-8')
    print(f'P1-A5 completed: {sum(checks.values())}/{len(checks)} checks passed', flush=True)


if __name__ == '__main__':
    main()
