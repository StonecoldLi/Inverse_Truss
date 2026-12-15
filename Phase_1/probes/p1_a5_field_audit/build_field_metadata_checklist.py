"""Inventory field assets by content without extracting or modifying them."""

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / 'stage_4/Dataset'
PHASE0 = ROOT / 'Phase_0/probes/field_formats_output.tsv'
SPEC = ROOT / 'Phase_1/04_approved_spec.md'


def snapshot():
    """Use metadata unaffected by normal read-only access."""
    return {
        p.relative_to(DATA).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(DATA.rglob('*')) if p.is_file()
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def phase0_rows(path=PHASE0):
    with path.open(encoding='utf-8-sig') as stream:
        rows = (line.rstrip('\n').split('\t', 1) for line in stream if line.strip())
        return {item['path']: item for kind, payload in rows
                if kind in {'FIELD', 'FIELD_ERROR'} for item in [json.loads(payload)]}


def parse_transform(content):
    lines = content.strip().splitlines()
    marker = next((i for i, line in enumerate(lines)
                   if re.fullmatch(r'\s*MATRIX\s*=\s*', line)), None)
    if marker is None:
        return None
    matrix = np.array([[float(x) for x in row.split()] for row in lines[marker + 1:]])
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError('Expected a finite 4x4 matrix')
    rotation = matrix[:3, :3]
    version = re.search(r'^VERSION\s*=\s*(\d+)\s*$', content, re.MULTILINE)
    return {
        'version': int(version.group(1)) if version else None,
        'matrix': matrix.tolist(), 'translation_raw': matrix[:3, 3].tolist(),
        'rotation_determinant': float(np.linalg.det(rotation)),
        'rotation_orthogonality_frobenius': float(np.linalg.norm(rotation.T @ rotation - np.eye(3))),
        'homogeneous_row_max_error': float(np.max(np.abs(matrix[3] - [0, 0, 0, 1]))),
        'identity_max_error': float(np.max(np.abs(matrix - np.eye(4)))),
    }


def inspect_metric_zip(path):
    members = []
    with ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            member = {'name': info.filename, 'bytes': info.file_size,
                      'encrypted': bool(info.flag_bits & 1)}
            if Path(info.filename).suffix.lower() == '.txt':
                with archive.open(info) as stream:
                    raw = stream.read(65_537)
                if len(raw) > 65_536:
                    raise ValueError(f'Text entry exceeds inspection limit: {info.filename}')
                content = raw.decode('utf-8-sig')
                transform = parse_transform(content)
                if transform is not None:
                    member['transform'] = transform
                else:
                    member['note_body'] = content.strip()
            members.append(member)
    return {'members': members, 'matrix_count': sum('transform' in m for m in members)}


def list_rar(path):
    tar = Path(os.environ['SystemRoot']) / 'System32/tar.exe'
    result = subprocess.run([str(tar), '-tf', str(path)], cwd=HERE,
                            capture_output=True, check=True)
    return result.stdout.decode('utf-8').splitlines()


def inventory(initial):
    started = perf_counter()
    baseline = phase0_rows()
    by_size = defaultdict(list)
    for name, (size, _) in initial.items():
        by_size[size].append(name)

    hashes = {}
    groups = []
    dispositions = {}
    for size, names in by_size.items():
        if len(names) == 1:
            continue  # Different byte sizes cannot be exact copies.
        by_hash = defaultdict(list)
        for name in names:
            hashes[name] = sha256(DATA / name)
            by_hash[hashes[name]].append(name)
        for digest, matches in by_hash.items():
            if len(matches) == 1:
                continue
            cross_project = len({name.split('/', 1)[0] for name in matches}) > 1
            canonical = None if cross_project else min(matches, key=lambda p: (len(p), p))
            group = {'paths': sorted(matches), 'sha256': digest, 'bytes_per_file': size,
                     'scope': 'cross_project' if cross_project else 'within_project',
                     'canonical_for_probe': canonical}
            groups.append(group)
            for name in matches:
                dispositions[name] = ('跨项目隔离待核' if cross_project else
                                      '本探针主路径' if name == canonical else '同项目副本')
    digest_seconds = perf_counter() - started

    rar, wrp, metric_zips, rows = {}, {}, {}, []
    for name, (size, _) in initial.items():
        path = DATA / name
        suffix = path.suffix.lower()
        previous = baseline.get(name)
        rows.append({
            'path': name, 'bytes': size, 'extension': suffix,
            'dedup_disposition': dispositions.get(name, '内容独立'),
            'sha256': hashes.get(name),
            'dedup_evidence': 'full_sha256' if name in hashes else 'unique_file_size',
            'phase0_size_matches': previous is not None and previous.get('bytes') == size,
        })
        if suffix == '.wrp':
            with path.open('rb') as stream:
                wrp[name] = {'header_hex': stream.read(32).hex(), 'body_inspected': False}
        elif suffix == '.rar':
            members = list_rar(path)
            prior_members = (previous or {}).get('first', [])
            rar[name] = {'members': members, 'phase0_first_members': prior_members,
                         'phase0_first_members_confirmed': bool(prior_members) and
                         all(m in members for m in prior_members), 'extracted': False}
        elif path.name in {'Metric-B01.zip', 'Metric-B02.zip'}:
            metric_zips[name] = inspect_metric_zip(path)

    return {
        'asset_count': len(rows), 'asset_bytes': sum(row['bytes'] for row in rows),
        'extension_counts': dict(Counter(row['extension'] for row in rows)), 'assets': rows,
        'content_unique_count': len(rows) - sum(len(g['paths']) - 1 for g in groups),
        'duplicate_groups': groups, 'full_sha256_file_count': len(hashes),
        'full_sha256_bytes': sum(initial[name][0] for name in hashes),
        'phase0_record_count': len(baseline),
        'phase0_paths_missing_now': sorted(set(baseline) - set(initial)),
        'phase0_paths_missing_or_size_changed': [row['path'] for row in rows
                                                 if not row['phase0_size_matches']],
        'wrp': wrp, 'rar': rar, 'metric_zip': metric_zips,
        'tongzhou_7': {'has_load_step_log': False, 'basis': 'PI 已确认，批准工单 §1.1 裁决 3',
                       'track': '5.2', 'grade': 'G/D 级实建几何资产'},
        'seconds': {'size_groups_and_full_hashes': digest_seconds,
                    'archive_metadata': perf_counter() - started - digest_seconds},
    }


def checklist(data):
    lines = [
        '# P1-A5 实测资产补录核查单', '',
        '## 归档与去重', '',
        ('[事实] 按 `stage_4/Dataset/` 相对路径登记 '
         f'{data["asset_count"]} 份、{data["asset_bytes"]:,} 字节，区分出 '
         f'{data["content_unique_count"]} 份不同字节内容。不同字节数直接排除完全同内容，'
         f'{data["full_sha256_file_count"]} 份等长候选逐字节读取并计算全文件 SHA-256。'
         '压缩包以外层文件为资产，内外层副本关系待核。'),
        '', '[事实] 通州单体 7 无加载分级日志。依据批准工单 §1.1 裁决 3 和 P1-A5，'
        '归属轨 5.2（G/D 级实建几何资产）。', '',
    ]
    for group in data['duplicate_groups']:
        canonical = group['canonical_for_probe']
        lines.append(f'- [事实] 全文件 SHA-256 `{group["sha256"]}`')
        lines.extend(f'  - `{name}`' for name in group['paths'])
        if canonical:
            lines.append(f'  - [事实] 本探针取 `{canonical}` 作 20241122 唯一输入。')
        else:
            lines.append('  - [待确认] 两路径均在台账标为跨项目隔离，归属与原始导出路径待 PI 确认。')
    lines.extend(['', '## WRP、RAR 和 Metric ZIP 只读清单', '',
                  f'[事实] {len(data["wrp"])} 份 WRP 已检文件头。'
                  f'{len(data["rar"])} 份 RAR 已列成员。以下 ZIP 文本均在内存读取。', ''])
    lines.extend(f'- WRP `{name}`' for name in data['wrp'])
    for name, archive in data['rar'].items():
        lines.append(f'- RAR `{name}`')
        lines.extend(f'  - `{member}`' for member in archive['members'])
    for name, archive in data['metric_zip'].items():
        lines.append(f'- ZIP `{name}`，{archive["matrix_count"]} 个 4×4 矩阵')
        for member in archive['members']:
            detail = f'`{member["name"]}`'
            if 'transform' in member:
                matrix = member['transform']
                detail += f'，平移 `{matrix["translation_raw"]}`'
                if matrix['identity_max_error'] <= 1e-12:
                    detail += '，在 1e−12 内为单位阵'
            elif 'note_body' in member:
                detail += f'，正文为 `{member["note_body"]}`' if member['note_body'] else '，正文空，说明见文件名'
            lines.append(f'  - {detail}')
    lines.extend([
        '', '[待确认] B02 的说明以 `007_Station 001_Scan 01` 为基准。B01 的 '
        '`002_Station 001_Scan 01` 为单位阵，基准定义、矩阵方向和坐标单位待核。'
        '两个 ZIP 位于 20240407 目录。矩阵全文和数值校验见 `metrics.json` 的 `inventory.metric_zip`。', '',
        '## 请 PI 补录', '',
        '- [待确认] 珠海 LAS 原始导出单位、XYZ 坐标系、裁剪边界和杆件编号，'
        '以及实测或设计管径、端部位置、扫描时结构状态。',
        '- [待确认] 通州两期 TXT 的导出单位与轴向定义、站点与基准来源、'
        '稳定标靶或地面和支墩位置，以及扫描时段与遮挡记录。',
        '- [待确认] 厦门北站和通州的 `1-42 -1cm-I.txt` 原始项目归属、扫描日期和导出链。',
        '- [待确认] WRP 补录软件版本、工程/站号、网格或点云类型、单位及变换，'
        '提供保留坐标与站信息的开放格式 PLY、OBJ 或 E57 导出。',
        '- [待确认] RAR 补录内层文件与现有散文件的对应、所属站次、是否完整、'
        '验证用原文件校验值，以及 20241124 是否有可独立提供的点云导出。',
        '- [待确认] Metric B01/B02 补录源站、目标基准、矩阵乘法/坐标方向与平移单位。', '',
        '## 57 份资产逐项映射', '',
        '| 相对路径 | 字节 | 去重状态 |', '|---|---:|---|',
    ])
    lines.extend(f'| `{row["path"]}` | {row["bytes"]:,} | {row["dedup_disposition"]} |'
                 for row in data['assets'])
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    before = snapshot()
    result = inventory(before)
    if snapshot() != before:
        raise RuntimeError('Dataset inventory changed during the probe')
    (HERE / 'field_metadata_checklist.md').write_text(checklist(result), encoding='utf-8')
