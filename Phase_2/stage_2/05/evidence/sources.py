"""Read only public score tables and metadata. Never import an experiment runner."""
import csv
from collections import defaultdict
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
STAGE = OUT.parents[1]
ROOT = STAGE.parents[1]
PHASE1 = ROOT / 'Phase_1/probes/p1_a3b_mst_reconcile'
SOURCES = {}
PRODUCTS = {}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def content(path):
    path = (STAGE / path).resolve()
    require(path.suffix in ('.csv', '.json') and 'sealed' not in path.parts, path)
    data = path.read_bytes()
    SOURCES[path.relative_to(ROOT).as_posix()] = sha256(data).hexdigest()
    return data.decode('utf-8-sig')


def records(path):
    return list(csv.DictReader(StringIO(content(path))))


def meta(path):
    return json.loads(content(path))


def group(rows, *keys):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in keys)].append(r)
    return by


def unique(rows, *keys):
    by = {tuple(r[k] for k in keys): r for r in rows}
    require(len(by) == len(rows), f'duplicate key in {keys}')
    return by


def mean(values):
    a = [float(x) for x in values if x not in (None, '')]
    require(all(map(math.isfinite, a)), 'nonfinite metric')
    return math.fsum(a) / len(a) if a else None


def same(x, y, where):
    if x in ('', None) or y in ('', None):
        require(x in ('', None) and y in ('', None), (where, x, y))
    else:
        require(math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-15), (where, x, y))


def table(name, rows):
    rows = list(rows)
    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    PRODUCTS[name+'.csv'] = buf.getvalue().encode('utf-8')
    return len(rows)


def report(name, data):
    PRODUCTS[name+'.json'] = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True,
                                           allow_nan=False)+'\n').encode('utf-8')


def finish(write):
    report('checksums', dict(inputs=SOURCES, outputs={n: sha256(b).hexdigest() for n, b in PRODUCTS.items()}))
    for n, buf in PRODUCTS.items():
        if write:
            (OUT / n).write_bytes(buf)
        else:
            require((OUT / n).read_bytes() == buf, f'{n} differs from recorded result')
    print('Wrote' if write else 'Verified', len(PRODUCTS), 'files from', len(SOURCES), 'historical files')
