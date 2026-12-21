"""05.1 only. Generate once with --record. Default mode rechecks without writes."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import os
import sys

sys.dont_write_bytecode = True
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P2 = ROOT / 'Phase_2'
STAGE = HERE.parent
PILOT = ROOT / 'stage_3/3D_SpatialStructures/phase2'
SOURCES = [PILOT / 'pilot_models.py', PILOT.parent / 'phase1/benchmarks.py',
           STAGE / '04/condition/fe43.py', STAGE / '03/model03.py',
           P2 / 'stage_2/03/ops.py', P2 / 'stage_2/02/geometry02.py',
           P2 / 'src/p2_schema/schema.py']


def require(ok, why):
    if not ok:
        raise ValueError(why)


def as_json(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False,
                       default=lambda a: a.tolist()) + '\n').encode()


def verify(files, record):
    for name, data in files.items():
        path = HERE / name
        if path.exists():
            require(path.read_bytes() == data, f'changed {name}, archive preserved')
        else:
            require(record, f'missing {name}')
    for name, data in files.items():
        if not (HERE / name).exists():
            with (HERE / name).open('xb') as dest:
                dest.write(data)
    print('verified', ', '.join(files))


def table(rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('utf-8-sig')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--sources', action='store_true')
    stages.add_argument('--inputs', action='store_true')
    stages.add_argument('--physics', action='store_true')
    args = parser.parse_args()
    require(__debug__, 'use Python without -O')
    sources = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                   sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in SOURCES})
    verify({'sources.json': as_json(sources)}, args.record)
    if args.sources:
        return
    sys.path[:0] = [str(PILOT), str(STAGE / '04/condition'), str(STAGE / '03')]
    from inputs05 import fixtures
    data = fixtures()
    verify({'inputs.json': as_json(data)}, args.record)
    if args.inputs:
        return
    from physics05 import solve_all, compare
    answers, rows, controls = solve_all(data)
    pairs = compare(data,answers)
    verify({'responses.json': as_json(answers), 'family_checks.csv': table(rows),
            'negative_checks.csv': table(controls)}, args.record)
    print(len(rows), 'FE checks, worst', max(r['max_rel_check'] for r in rows))
    for r in pairs:
        if r['comparison']=='single_area':
            print(r['case'],r['load'], 'u N R',r['u'],r['N'],r['R'])
    if args.physics:
        return
    from interface05 import probe
    families, features = probe(data)
    results = compare(data,answers,features)
    verify({'families.csv': table(families), 'invariance.csv': table(results)}, args.record)
    for r in families:
        print(r['case'],r['graph_error'],r['local_features'])
    print('05.1 only. No eligible B11 prediction.')


if __name__ == '__main__':
    main()
